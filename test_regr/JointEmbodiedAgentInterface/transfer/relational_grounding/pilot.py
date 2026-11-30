"""Fit the public spatial observer calibration and compare frozen LIBERO planners."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from domiknows.generation.dfa.predicate_monitor import find_predicate_monitor
from ...generalization.executor_policy import EXECUTOR, bind_plan_policy, pick_place_profile
from ..matched_baseline.evaluate import input_record
from ..matched_baseline.protocol import common_prompt
from ..protocol import digest, episodes, freeze, public_input, read, sha
from ..repair.common import build_runtime, graph_decode
from ..repair.input_protocol import constraint_context, generation_context
from ..repair.objective import base_teacher
from ..repair.protocol import verify
from .diagnose import load_planner
from .head import FORMAT, RELATIONS, PointerPreference, RelationHead, Request, align, bias_for, observer_prompt, request

MIN_RELIABILITY = .8
MIN_VALIDATION_COVERAGE = 8
THRESHOLDS = (.65, .75, .85, .90)
PREFIX = ["skill:pick", "arg:target_entity_name"]


class VisualObserver:
    """Use the frozen pretrained Qwen LM head to read candidate/anchor relationships."""

    def __init__(self, planner):
        self.planner = planner
        tokenizer = planner.processor.tokenizer
        self.tokens = []
        for key in "ABU":
            ids = {t[0] for text in (key, " " + key)
                   if len(t := tokenizer.encode(text, add_special_tokens=False)) == 1}
            if not ids:
                raise ValueError("observer answer code is unavailable")
            self.tokens.append(sorted(ids))
        if sum(map(len, self.tokens)) != len(set().union(*self.tokens)):
            raise ValueError("observer answers share tokenizer IDs")

    @torch.inference_mode()
    def observe(self, images, query, candidates):
        values = []
        planner = self.planner
        # Joint label-head fitting changes LoRA. The observer interprets its
        # own text answers with the fixed pretrained base and native LM head.
        with base_teacher(planner.model):
            for left, right in (candidates, candidates[::-1]):
                text = observer_prompt(query, left, right)
                obs = {"instruction": text, "images": tuple(images), "_matched_core": text, "entity_table": ()}
                inputs, _ = planner._prepare_inputs_and_boundaries("vlabench", obs, ())
                output = planner.model(**planner._inputs_to_model_device(inputs), use_cache=False, logits_to_keep=1)
                values.append(torch.stack([output.logits[0, -1, ids].float().logsumexp(0) for ids in self.tokens]).cpu())
        if any(not bool(v.isfinite().all()) for v in values):
            raise ValueError("nonfinite visual observer output")
        return align(*values).clone()


def fit(rows):
    by_split = {name: [r for r in rows if r["split"] == name] for name in ("train", "validation")}
    training, validation = (by_split[key] for key in ("train", "validation"))
    if set(r["source_episode"] for r in training) & set(r["source_episode"] for r in validation):
        raise ValueError("overlapping source identities across the fit and selection sets")

    def tensors(records):
        return (torch.tensor([r["logits"] for r in records]),
                torch.tensor([RELATIONS.index(r["query"]["relation"]) for r in records]),
                torch.tensor([r["target"] for r in records]))

    x, relations, targets = tensors(training)
    # Each observer record contains both answer orders. Fit both equivalent
    # presentations, including when a directional source label is correlated
    # with the display order in the original rendering.
    x = torch.cat((x, x[:, (1, 0, 2)]))
    relations = relations.repeat(2)
    targets = torch.cat((targets, torch.where(targets < 2, 1 - targets, targets)))
    for rel in range(len(RELATIONS)):
        if set(targets[relations == rel].tolist()) != {0, 1, 2}:
            raise ValueError("both choice orders and unknown are required in each training relation")
    head = RelationHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.04)
    for _ in range(160):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(x, relations), targets) + .01 * (
            head.log_scale.square().mean() + head.unknown_bias.square().mean()
        )
        loss.backward()
        optimizer.step()
    h, relation_ids, labels = tensors(validation)
    with torch.no_grad():
        probabilities = head(h, relation_ids).softmax(-1)
    thresholds, reports = {}, {}
    for i, name in enumerate(RELATIONS):
        selected = relation_ids == i
        scores, truth = probabilities[selected], labels[selected]
        prediction = scores.argmax(-1)
        correct = prediction == truth
        options = []
        for threshold in THRESHOLDS:
            covered = (prediction < 2) & (scores[:, :2].amax(-1) >= threshold)
            seen, right = int(covered.sum()), int((covered & correct).sum())
            if seen >= MIN_VALIDATION_COVERAGE and right / seen >= MIN_RELIABILITY:
                options.append((seen, right, -threshold))
        if options:
            seen, right, negative_threshold = max(options)
            thresholds[name] = -negative_threshold
        else:
            thresholds[name], seen, right = None, 0, 0
        reports[name] = {"examples": len(truth), "covered": seen, "correct_covered": right,
                         "argmax_correct": int(correct.sum())}
    return head.eval(), thresholds, reports


def train(planner, root, source, protocol):
    config = read(source)
    if {row["split"] for row in config["cases"]} != {"train", "validation"}:
        raise ValueError("training input includes an unexpected split")
    observer = VisualObserver(planner)
    rows = []
    with (root / "source_observer.jsonl").open("x") as stream:
        for i, row in enumerate(config["cases"], 1):
            if any(sha(p) != expected for p, expected in row["files"].items()):
                raise ValueError("source case image changed")
            query = Request(**row["query"])
            logits = observer.observe(row["images"], query, row["candidate_ids"])
            record = {**row, "logits": logits.tolist()}
            rows.append(record)
            stream.write(json.dumps(record) + "\n")
            if i % 25 == 0:
                stream.flush()
                print(f"[spatial-head] source observations {i}/{len(config['cases'])}", flush=True)
    save_head(root, source, protocol, rows, root / "source_observer.jsonl")


def save_head(root, source, protocol, rows, trace):
    head, thresholds, report = fit(rows)
    evidence = {"thresholds": thresholds, "metrics": report, "observer_trace_sha256": sha(trace),
                "source_manifest_sha256": sha(source)}
    if thresholds["on"] is None:
        freeze(root / "validation.json", {"qualified": False, **evidence})
        raise ValueError("source validation did not qualify support-relation scoring")
    head_path = root / "head.pt"
    with head_path.open("xb") as stream:
        torch.save({"format": FORMAT, "epoch_6_sha256": protocol["checkpoint_sha256"],
                    "weights": head.state_dict(), "thresholds": thresholds,
                    "source_manifest_sha256": evidence["source_manifest_sha256"]}, stream)
    freeze(root / "validation.json", {"qualified": True, **evidence, "head_sha256": sha(head_path)})


def calibrate(root, source, protocol, trace):
    with trace.open() as stream:
        rows = [json.loads(line) for line in stream]
    cases = read(source)["cases"]
    if [{k: v for k, v in row.items() if k != "logits"} for row in rows] != cases:
        raise ValueError("cached observer features do not match the frozen source inputs")
    values = torch.tensor([row["logits"] for row in rows])
    if values.shape != (len(rows), 3) or not bool(values.isfinite().all()):
        raise ValueError("cached observer logits are incomplete or nonfinite")
    save_head(root, source, protocol, rows, trace)


@contextmanager
def preference(policy, corrections):
    bound = find_predicate_monitor(policy)
    if bound is None or getattr(bound, "generation_preference", None) is not None:
        raise ValueError("expected a bound executor DFA with no other soft preference")
    bound.generation_preference = PointerPreference(corrections)
    try:
        yield
    finally:
        del bound.generation_preference


def traced_plan(planner, runtime, bound, policy):
    decisions = []
    planner.decision_observer = decisions.append
    try:
        plan, labels, _ = graph_decode(planner, runtime, bound, policy)
    finally:
        del planner.decision_observer
    candidates = [r for r in decisions if r["prefix"] == PREFIX]
    if len(candidates) > 1 or not policy.accepts(labels):
        raise ValueError("unexpected pick boundary or rejected plan")
    return plan, labels, next(iter(candidates), None)


def relation_correction(observer, head, thresholds, public, decision):
    query = request(public["instruction"])
    if query is None or decision is None:
        return {}, {"reason": "no scoped source relationship"}
    threshold = thresholds[query.relation]
    if threshold is None:
        return {}, {"reason": "unqualified source relation"}
    visible = set(public["visible_entity_ids"])
    allowed = [token for token in decision["allowed"]
               if token.startswith("obj:") and int(token[4:]) in visible]
    if len(allowed) < 2 or decision["chosen"] not in allowed:
        return {}, {"reason": "both candidate pointers must be visible"}
    raw = decision["unmasked_logits"]
    legal = sorted(allowed, key=lambda token: -(raw[token] + decision.get("log_bias", {}).get(token, 0.)))[:2]
    ids = tuple(int(token[4:]) for token in legal)
    logits = observer.observe(public["images"], query, ids)
    with torch.no_grad():
        probabilities = head(logits, torch.tensor(RELATIONS.index(query.relation))).softmax(-1).tolist()
    offsets = bias_for(probabilities, threshold)
    return {token: amount for token, amount in zip(legal, offsets) if amount}, {
        "query": vars(query), "ids": ids, "posterior": probabilities, "threshold": threshold
    }


def evaluate(planner, runtime, manifest_path, output, protocol, head_path=None):
    manifest = read(manifest_path)
    audit = read(manifest_path.parent / "split_audit.json")
    coverage = episodes(manifest)
    if not audit["passed"] or {e["episode_id"] for e in coverage} != {r["episode_id"] for r in audit["scenes"]}:
        raise ValueError("confirmation provenance differs")
    if head_path:
        calibration = read(head_path.parent / "validation.json")
        stored = torch.load(head_path, map_location="cpu", weights_only=True)
        if (stored["format"] != FORMAT or stored["epoch_6_sha256"] != protocol["checkpoint_sha256"]
                or not calibration["qualified"] or calibration["head_sha256"] != sha(head_path)
                or stored["source_manifest_sha256"] != calibration["source_manifest_sha256"]
                or stored["thresholds"] != calibration["thresholds"]):
            raise ValueError("relation head must be source qualified and bound to frozen Epoch 6")
        head = RelationHead()
        head.load_state_dict(stored["weights"], strict=True)
        head.eval()
        observer = VisualObserver(planner)
    vocab = runtime.vlabench_vocabulary
    rows, changed = [], 0
    for index, episode in enumerate(coverage, 1):
        public = public_input(episode)
        bound = generation_context(public, vocab)
        model_inputs, _ = planner._prepare_inputs_and_boundaries("vlabench", bound, ())
        input_hash = digest(input_record(planner.processor, bound["_matched_core"], public, None, model_inputs))
        policy = bind_plan_policy(EXECUTOR, vocab, 12, constraint_context(public), pick_place_profile())
        plan, labels, decision = traced_plan(planner, runtime, bound, policy)
        row = {"episode_id": episode["episode_id"], "input_hash": input_hash, "prediction": plan, "labels": labels}
        if head_path:
            delta, evidence = relation_correction(observer, head, stored["thresholds"], public, decision)
            corrected, corrected_labels = plan, labels
            if delta:
                with preference(policy, {vocab.label_for_token(token): value for token, value in delta.items()}):
                    corrected, corrected_labels, _ = traced_plan(planner, runtime, bound, policy)
            changed += corrected != plan
            row["repair"] = {"prediction": corrected, "labels": corrected_labels, "log_bias": delta,
                             "evidence": evidence}
        rows.append(row)
        if index % 10 == 0:
            print(f"[spatial-confirmation] E{protocol['epoch']} {index}/{len(coverage)}", flush=True)
    with (output / "predictions.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    freeze(output / "complete.json", {"episodes": len(rows), "epoch": protocol["epoch"], "changed": changed,
                                      "checkpoint_sha256": protocol["checkpoint_sha256"],
                                      "manifest_sha256": sha(manifest_path),
                                      "head_sha256": sha(head_path) if head_path else None,
                                      "predictions_sha256": sha(output / "predictions.jsonl")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "calibrate", "evaluate"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--observer-trace", type=Path)
    args = parser.parse_args()
    config = read(args.archive / "config.json")
    protocol = read(args.archive / "protocol.json")
    verify(config)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == "calibrate":
        if protocol["epoch"] != 6 or args.observer_trace is None:
            raise ValueError("cached calibration requires the frozen E6 source observer trace")
        calibrate(args.output, args.manifest, protocol, args.observer_trace)
        return
    _, (runtime, *_unused) = build_runtime(config, args.output / "runtime", "cuda:0")
    planner = load_planner(config, protocol, runtime)
    with common_prompt(planner):
        if args.mode == "train":
            if protocol["epoch"] != 6:
                raise ValueError("spatial head requires frozen E6")
            train(planner, args.output, args.manifest, protocol)
        else:
            evaluate(planner, runtime, args.manifest, args.output, protocol, args.head)


if __name__ == "__main__":
    main()
