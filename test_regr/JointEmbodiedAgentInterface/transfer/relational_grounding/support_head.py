"""Learn support-relation grounding with a frozen Epoch 3 planner."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ...generalization.executor_policy import pick_place_profile
from .. import source_stage2 as stage
from ..matched_baseline.protocol import common_prompt
from ..protocol import episodes, freeze, public_input, read, sha
from ..repair.common import build_runtime, fresh_planner, graph_decode, load_checkpoint
from ..repair.objective import base_teacher
from .head import align, bias_for, observer_prompt, request
from .pilot import PREFIX, VisualObserver, preference
from .support_pairs import support_label


FORMAT = "frozen-stage2-support-head-v1"
SEED = 42
THRESHOLDS = (.65, .75, .85, .90, .95)


class SupportHead(nn.Module):
    """Use frozen multimodal features before the native A/B/unknown projection."""

    def __init__(self, width):
        super().__init__()
        self.scorer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, ordered):
        logits = self.scorer(ordered)
        return (logits[..., 0, :] + logits[..., 1, (1, 0, 2)]) * .5


class SupportObserver(VisualObserver):
    @torch.no_grad()
    def features(self, images, query, candidates):
        planner = self.planner
        states, scores = [], []
        with base_teacher(planner.model):
            for left, right in (candidates, candidates[::-1]):
                instruction = observer_prompt(query, left, right)
                context = {"instruction": instruction, "images": tuple(images),
                           "_matched_core": instruction, "entity_table": ()}
                inputs, _ = planner._prepare_inputs_and_boundaries("vlabench", context, ())
                output = planner.model(**planner._inputs_to_model_device(inputs),
                                       output_hidden_states=True, use_cache=False, logits_to_keep=1)
                states.append(output.hidden_states[-1][0, -1].float().cpu())
                scores.append(torch.stack([output.logits[0, -1, ids].float().logsumexp(0)
                                           for ids in self.tokens]).cpu())
        features, native = torch.stack(states), align(*scores)
        if not bool(features.isfinite().all() and native.isfinite().all()):
            raise ValueError("nonfinite support observer output")
        return features, native


def source_metrics(rows, logits, threshold):
    correct, covered, unknown, false_unknown = 0, 0, 0, 0
    grouped = defaultdict(list)
    scores = logits.softmax(-1)
    for row, probs in zip(rows, scores, strict=True):
        target = row["private"]["target"]
        choice = int(probs.argmax())
        active = choice < 2 and float(probs[choice]) >= threshold
        covered += active
        correct += active and choice == target
        if target == 2:
            unknown += 1
            false_unknown += active
        else:
            grouped[row["pair"]].append(active and choice == target)
    if any(len(members) != 2 for members in grouped.values()):
        raise ValueError("source metrics require both scenes of each labeled pair")
    return {"examples": len(rows), "covered": covered, "correct_covered": correct,
            "pair_count": len(grouped), "both_scenes_correct": sum(all(members) for members in grouped.values()),
            "ambiguous_cases": unknown, "false_ambiguous_activations": false_unknown}


def fit(features, native, rows):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    y = torch.tensor([row["private"]["target"] for row in rows])
    if set(y[train].tolist()) != {0, 1, 2}:
        raise ValueError("source fit requires both alternatives and ambiguous cases")
    head = SupportHead(features.shape[-1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=4e-4, weight_decay=.01)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(30):
        for batch in torch.tensor(train)[torch.randperm(len(train), generator=generator)].split(24):
            optimizer.zero_grad(set_to_none=True)
            logits = head(features[batch])
            loss = F.cross_entropy(logits, y[batch], weight=torch.tensor([1., 1., 2.]))
            loss.backward()
            optimizer.step()
    head.eval()
    with torch.no_grad():
        all_logits = head(features)

    def metrics(split, predictions, threshold):
        indices = [i for i, row in enumerate(rows) if row["split"] == split]
        return source_metrics([rows[i] for i in indices], predictions[indices], threshold)

    options = []
    for threshold in THRESHOLDS:
        result = metrics("calibration", all_logits, threshold)
        if (result["covered"] >= 24 and result["correct_covered"] / result["covered"] >= .85
                and result["false_ambiguous_activations"] <= 2):
            options.append((result["both_scenes_correct"], result["correct_covered"], threshold, result))
    threshold, calibration = (max(options, key=lambda item: item[:3])[2:] if options else (None, None))
    validation = metrics("validation", all_logits, threshold if threshold is not None else 0.)
    native_validation = metrics("validation", native, 0.)
    qualified = (threshold is not None and validation["covered"] >= 24
                 and validation["correct_covered"] / validation["covered"] >= .85
                 and validation["both_scenes_correct"] / validation["pair_count"] >= .60
                 and validation["both_scenes_correct"] > native_validation["both_scenes_correct"]
                 and validation["false_ambiguous_activations"] <= 3)
    return head, {"qualified": bool(qualified), "threshold": threshold, "calibration": calibration,
                  "validation": validation, "native_observer_validation": native_validation}


def planner_at_epoch3(selection, output, device):
    checkpoint = selection["checkpoints"]["3"]
    if sha(checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("Epoch 3 planner checkpoint changed")
    config, _ = stage.checkpoint_record(Path(selection["archive"]), 6)
    _, (runtime, *_) = build_runtime(config, output / "runtime", device)
    planner = fresh_planner(config, runtime, "joint")
    payload = load_checkpoint(checkpoint["path"], planner, "joint", checkpoint["settings_sha256"])
    if payload["epoch"] != 3 or payload["grounding_residual"] or payload["primary_role_hints"]:
        raise ValueError("unexpected Epoch 3 grounding configuration")
    return planner.requires_grad_(False).eval(), runtime


def train(planner, manifest, output, checkpoint_sha):
    source = read(manifest)
    rows = source["cases"]
    if source["format"] != "synthetic-mujoco-support-pairs-v1" or set(source["counts"]) != {
        "train", "calibration", "validation"
    }:
        raise ValueError("expected three non-LIBERO source splits")
    observer = SupportObserver(planner)
    features, scores = [], []
    for n, row in enumerate(rows, 1):
        inputs = row["public"]
        if any(sha(p) != row["files"][p] for p in inputs["images"]):
            raise ValueError("synthetic source image changed")
        if support_label(row["private"]["geometry"]) != row["private"]["target"]:
            raise ValueError("source label disagrees with known geometry")
        query = request(inputs["instruction"])
        if query is None or query.relation != "on":
            raise ValueError("expected a public support phrase")
        member, native = observer.features(inputs["images"], query, inputs["candidate_ids"])
        features.append(member)
        scores.append(native)
        if n % 32 == 0:
            print(f"[support-head] extracted {n}/{len(rows)} frozen features", flush=True)
    head_inputs = torch.stack(features)
    native = torch.stack(scores)
    torch.save({"features": head_inputs, "native_scores": native,
                "case_ids": [row["episode_id"] for row in rows]}, output / "source_features.pt")
    head, report = fit(head_inputs, native, rows)
    checkpoint = output / "head.pt"
    torch.save({"format": FORMAT, "epoch3_sha256": checkpoint_sha, "width": head_inputs.shape[-1],
                "weights": head.state_dict(), "threshold": report["threshold"]}, checkpoint)
    freeze(output / "validation.json", {**report, "epoch3_sha256": checkpoint_sha,
        "head_sha256": sha(checkpoint), "source_manifest_sha256": sha(manifest),
        "source_features_sha256": sha(output / "source_features.pt"), "implementation_sha256": sha(__file__)})
    print(f"[support-head] {report}", flush=True)


def corrected_plan(planner, runtime, observer, head, threshold, row, public, record, bound, policy, decisions):
    query = request(public["instruction"])
    pointer = next((decision for decision in decisions if decision["prefix"] == PREFIX), None)
    if query is None or query.relation != "on" or pointer is None:
        return record, {"reason": "outside support-relation scope"}
    evidence = set(public.get("visible_entity_ids", ()))
    candidate_tokens = [token for token in pointer["allowed"] if token.startswith("obj:")
                        and int(token.removeprefix("obj:")) in evidence]
    if len(candidate_tokens) < 2 or pointer["chosen"] not in candidate_tokens:
        return record, {"reason": "fewer than two visible legal candidates"}
    legal = sorted(candidate_tokens, key=lambda token: -pointer["unmasked_logits"][token])[:2]
    ids = tuple(int(token.removeprefix("obj:")) for token in legal)
    features, native = observer.features(public["images"], query, ids)
    with torch.no_grad():
        probs = head(features).softmax(-1).tolist()
    offsets = bias_for(probs, threshold)
    audit = {"candidates": ids, "posterior": probs, "threshold": threshold, "offsets": offsets,
             "raw_scores": [pointer["unmasked_logits"][token] for token in legal],
             "native_observer_scores": native.tolist()}
    if not any(offsets):
        return record, audit
    vocab = runtime.vlabench_vocabulary
    correction = {vocab.label_for_token(token): offset for token, offset in zip(legal, offsets, strict=True)}
    with preference(policy, correction):
        plan, labels, _ = graph_decode(planner, runtime, bound, policy, budget=stage.MAX_LABELS)
    if not policy.accepts(labels):
        raise ValueError(f"soft preference changed hard legality for {row['episode_id']}")
    return {**record, "prediction": plan, "labels": labels}, audit


def decode(planner, runtime, manifest, output, path, checkpoint_sha):
    import json

    validation = read(path.parent / "validation.json")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if (not validation["qualified"] or validation["head_sha256"] != sha(path)
            or weights["format"] != FORMAT or weights["epoch3_sha256"] != checkpoint_sha
            or weights["threshold"] != validation["threshold"] or validation["implementation_sha256"] != sha(__file__)):
        raise ValueError("head must be qualified on the frozen independent source validation set")
    head = SupportHead(weights["width"]).eval()
    head.load_state_dict(weights["weights"], strict=True)
    observer = SupportObserver(planner)
    predictions, corrected = [], []
    audit = []
    rows = episodes(read(manifest))
    if len(rows) != 100 or len({row["episode_id"] for row in rows}) != 100:
        raise ValueError("confirmation requires 100 unique external scenes")
    for n, row in enumerate(rows, 1):
        decisions = []
        planner.decision_observer = decisions.append
        try:
            (record, bound, policy), = stage.predict(planner, runtime, [row], stage.EXECUTOR, 1, True,
                                                     profile=pick_place_profile())
        finally:
            del planner.decision_observer
        fixed, evidence = corrected_plan(planner, runtime, observer, head, weights["threshold"], row,
                                         public_input(row), record, bound, policy, decisions)
        predictions.append(record)
        corrected.append(fixed)
        audit.append({"episode_id": row["episode_id"], "changed": record["prediction"] != fixed["prediction"],
                      **evidence})
        if n % 20 == 0:
            print(f"[support-head] confirmation decoded {n}/{len(rows)}", flush=True)
    for mode, records in (("baseline", predictions), ("grounded", corrected)):
        folder = output / mode
        folder.mkdir(exist_ok=False)
        with (folder / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
    freeze(output / "trace.json", {"manifest_sha256": sha(manifest), "head_sha256": sha(path),
                                  "epoch3_sha256": checkpoint_sha, "corrections": audit})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train", "decode"))
    cli.add_argument("--selection", required=True, type=Path)
    cli.add_argument("--manifest", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--head", type=Path)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if (args.mode == "decode") != (args.head is not None):
        cli.error("only decode requires --head")
    selection = read(args.selection)
    args.output.mkdir(parents=True, exist_ok=False)
    planner, runtime = planner_at_epoch3(selection, args.output, args.device)
    checkpoint_sha = selection["checkpoints"]["3"]["sha256"]
    with common_prompt(planner):
        if args.mode == "train":
            train(planner, args.manifest, args.output, checkpoint_sha)
        else:
            decode(planner, runtime, args.manifest, args.output, args.head, checkpoint_sha)


if __name__ == "__main__":
    main()
