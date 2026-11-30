"""Run a bounded source-only preference comparison on a frozen E5 checkpoint."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import random

import torch

from test_regr.VLABenchAgentInterface.plan_codec import labels_to_plan
from test_regr.VLABenchAgentInterface.research.runtime import joint_log_bias

from ....generalization.executor_policy import bind_plan_policy
from ....utils.paired_references import PairedReferenceAudit
from ....utils.planner_context import planner_context
from ...anonymous_grounding.planner_binding.binding import BindingHead, operation_bindings
from ...anonymous_grounding.planner_binding.verification_protocol import exact_policy_search
from ...anonymous_grounding.train import visual
from ...campaign import save
from ...matched_baseline.evaluate import input_record
from ...matched_baseline.protocol import common_prompt
from ...protocol import digest, freeze, read, sha
from ...repair.common import build_runtime, fresh_planner, graph_decode
from ...repair.protocol import normalize_anonymous_prediction, verify
from ...repair.source_test import metric_columns
from ..objectives import pointer_steps, target_prefix
from ..train import FORMAT, capture_queries, neural_context, source_data
from .evidence import pick_source_evidence
from .objective import deployed_scores, loss_for_pointer

TRAIN_PER_TASK = 20
GENERATE_PER_TASK = 2
SHARED = "shared-verified"
FULL = "full-metadata"
POLICIES = (SHARED, FULL)
ARMS = ("planner", "archived_grounding", "archived_preference", "matched_ce", "evidence_rank")


def subset(rows, count):
    groups = defaultdict(list)
    for row in rows:
        groups[row["episode_id"].rsplit("/", 1)[0]].append(row)
    if len(groups) != 45 or any(len(group) < count for group in groups.values()):
        raise ValueError("frozen task groups do not support the pilot cohort")
    return [
        row for group in sorted(groups)
        for row in sorted(groups[group], key=lambda r: digest([42, r["episode_id"]]))[:count]
    ]


def load_planner(config, protocol, runtime):
    planner = fresh_planner(config, runtime, "joint")
    checkpoint = torch.load(protocol["checkpoint"], map_location="cpu", weights_only=True)
    if (checkpoint["format"], checkpoint["epoch"], checkpoint["settings_sha256"]) != (
        FORMAT, 5, protocol["settings_sha256"]
    ):
        raise ValueError("pilot requires the frozen Fresh Joint E5 checkpoint")
    expected = {
        name for name, _ in planner.named_parameters()
        if "lora_" in name or name.startswith("label_heads.")
    }
    if set(checkpoint["planner"]) != expected:
        raise ValueError("checkpoint parameter inventory differs")
    result = planner.load_state_dict(checkpoint["planner"], strict=False)
    if result.unexpected_keys or expected.intersection(result.missing_keys):
        raise ValueError("frozen planner weights did not load")
    planner.requires_grad_(False)
    planner.eval()
    planner.free_decoding = False
    return planner, {key: checkpoint[key] for key in ("grounding", "preference")}


def head_for(planner, feature_dim, weights):
    head = BindingHead(planner.backbone_hidden_size, visual_dim=feature_dim, max_gain=8.).to(planner.device)
    head.role_head.load_state_dict(weights, strict=True)
    with torch.no_grad():
        head.gain.fill_(torch.atanh(head.gain.new_tensor(.5)))
    head.gain.requires_grad_(False)
    return head


def policy_for(runtime, bound, row, name):
    if name == FULL:
        return runtime.dfa_for("vlabench", planner_context("vlabench", row["item"]))
    return bind_plan_policy(SHARED, runtime.vlabench_vocabulary, 12, {"entity_table": bound["entity_table"]})


def legal_positions(policy, labels, wanted):
    """Reproduce the decoder's token budget and finite policy bias."""
    result = {}
    state = policy.start_state
    with exact_policy_search(policy, []):
        for step, target in enumerate(labels):
            allowed = tuple(sorted(policy.allowed_tokens(state, remaining_steps=61 - step)))
            if target not in allowed:
                return None
            if step in wanted:
                result[step] = (allowed, joint_log_bias(policy, state, allowed))
            state = policy.step(state, target)
    return result if policy.is_accepting(state) else None


def evidence_for(row, record):
    identity = record["scene_path"]
    if sha(identity) != record["scene_sha256"]:
        raise ValueError("frozen training scene changed")
    return pick_source_evidence(
        planner_context("vlabench", row["item"])["instruction"],
        read(identity), record["canonical_entities"], record["binding"]["markers"],
    )


def cache_examples(planner, runtime, rows, features, scene_bindings, policies, path):
    vocab = runtime.vlabench_vocabulary
    result = []
    coverage = Counter()
    for index, row in enumerate(rows, 1):
        bound = neural_context(row, vocab)
        target = target_prefix(row["item"]["target_plan_labels"], vocab)
        labels = target.tolist()
        roles = list(pointer_steps(target, vocab))
        values, visible = visual(row, features, "cpu")
        supported = None
        if scene_bindings is not None:
            supported = evidence_for(row, scene_bindings[row["episode_id"]])
            if supported is not None:
                coverage["episodes_with_" + supported[0]] += 1
        observed = {step for step, _, pointer in roles if visible[pointer]}
        if not observed:
            continue
        with torch.no_grad(), capture_queries(planner) as captured:
            shifted = planner.shift_right("vlabench", target)
            logits = planner.sequence_logits("vlabench", bound, shifted).squeeze(0)
        if len(captured) != 1 or len(captured[0]) != len(labels) or len(logits) != len(labels):
            raise ValueError("causal prefix/query alignment changed")
        hidden, logits = captured[0].cpu(), logits.float().cpu()
        entry = {"episode_id": row["episode_id"], "features": values.cpu(), "visible": visible.cpu(), "steps": {}}
        source_count = sum(role == "source" for _, (role, _), _ in roles)
        for name in policies:
            policy = policy_for(runtime, bound, row, name)
            allowed = legal_positions(policy, labels, observed)
            if allowed is None:
                coverage[name + "_reference_rejected"] += 1
                continue
            steps = []
            for step, (role, column), pointer in roles:
                if step not in allowed:
                    continue
                legal, bias = allowed[step]
                deployed = logits[step].clone()
                for label, amount in bias.items():
                    deployed[label] += amount
                negatives = []
                if (supported is not None and role == "source" and source_count == 1
                        and step >= 2 and vocab.token_for_label(labels[step - 2]) == "skill:pick"):
                    if row["order"][pointer] == supported[1]:
                        negatives = [
                            vocab.label_for_token("obj:" + str(candidate))
                            for candidate, canonical in enumerate(row["order"])
                            if canonical in supported[2] and visible[candidate]
                            and vocab.label_for_token("obj:" + str(candidate)) in legal
                        ]
                    else:
                        coverage["evidence_reference_disagreements"] += 1
                if negatives:
                    coverage["rank_steps_" + supported[0]] += 1
                steps.append({
                    "query": hidden[step].float(), "logits": deployed,
                    "allowed": torch.tensor(legal, dtype=torch.long), "target": labels[step],
                    "role": column, "step": step, "evidence_negative_labels": negatives,
                })
                coverage[name + "_usable_pointers"] += 1
            entry["steps"][name] = steps
        result.append(entry)
        if index % 50 == 0:
            print(f"[preference-pilot] {path.stem} {index}/{len(rows)}", flush=True)
    torch.save(result, path)
    freeze(path.with_suffix(".json"), {"coverage": dict(coverage), "sample_episodes": len(rows), "sha256": sha(path)})
    return result, coverage


def on_device(entry, name, device):
    features = entry["features"].to(device)
    visible = entry["visible"].to(device)
    steps = [
        {key: value.to(device) if torch.is_tensor(value) else value for key, value in step.items()}
        for step in entry["steps"].get(name, ())
    ]
    return features, visible, steps


def train_heads(heads, cache, vocab, device, output):
    keys = ("matched_ce", "evidence_rank")
    optimizers = {key: torch.optim.AdamW(heads[key].role_head.parameters(), lr=1e-4, weight_decay=.01) for key in keys}
    rows = [on_device(row, SHARED, device) for row in cache if row["steps"].get(SHARED)]
    with (output / "training.jsonl").open("x") as log:
        for epoch in range(4):
            order = list(range(len(rows)))
            random.Random(42 + epoch).shuffle(order)
            for start in range(0, len(order), 8):
                batch = [rows[i] for i in order[start:start + 8]]
                for key in keys:
                    head, optimizer = heads[key], optimizers[key]
                    head.train()
                    optimizer.zero_grad(set_to_none=True)
                    ce, rank, pairs = [], [], 0
                    for x, visible, steps in batch:
                        for step in steps:
                            a, b, n = loss_for_pointer(head, step, x, visible, vocab, preference=key == "evidence_rank")
                            ce.append(a)
                            rank.append(b)
                            pairs += n
                    loss = torch.stack(ce).mean() + torch.stack(rank).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite pilot loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.role_head.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    log.write(json.dumps({"arm": key, "epoch": epoch + 1, "batch": start // 8 + 1,
                                          "loss": loss.item(), "ranking_pairs": pairs}) + "\n")
            log.flush()
            print(f"[preference-pilot] trained both heads for epoch {epoch+1}/4", flush=True)
    for key in keys:
        heads[key].eval()
        torch.save({"head": heads[key].role_head.state_dict(), "gain": 4.0}, output / (key + ".pt"))


def summarize(results, baseline="planner"):
    reference = results[baseline]
    return {
        arm: {
            "correct": sum(values.values()), "total": len(values),
            "corrected": sum(not reference[i] and answer for i, answer in values.items()),
            "overturned": sum(reference[i] and not answer for i, answer in values.items()),
            "wins_vs_matched_ce": sum(not results["matched_ce"][i] and answer for i, answer in values.items()),
            "losses_vs_matched_ce": sum(results["matched_ce"][i] and not answer for i, answer in values.items()),
        }
        for arm, values in results.items()
    }


def pointer_validation(heads, rows, vocab, device, output):
    reports = {}
    with torch.no_grad(), (output / "paired_pointers.jsonl").open("x") as log:
        for name in POLICIES:
            results = {arm: {} for arm in ARMS}
            for row in rows:
                x, visible, steps = on_device(row, name, device)
                for step in steps:
                    key = (row["episode_id"], step["step"])
                    decisions = {}
                    for arm in ARMS:
                        if arm == "planner":
                            scores = step["logits"].index_select(0, step["allowed"])
                        else:
                            scores, _ = deployed_scores(heads[arm], step, x, visible, vocab)
                        chosen = step["allowed"][int(scores.argmax())].item()
                        decisions[arm] = chosen
                        results[arm][key] = chosen == step["target"]
                    log.write(json.dumps({"policy": name, "episode_id": key[0], "step": key[1],
                                         "role": step["role"], "target": step["target"], "decisions": decisions}) + "\n")
            reports[name] = summarize(results)
    freeze(output / "pointer_results.json", reports)
    return reports


def plan_pointers(plan, keys):
    occurrence = Counter()
    pointers = {}
    for operation in plan:
        for role in keys:
            if role in operation["params"]:
                label = (operation["name"], role)
                occurrence[label] += 1
                pointers[(*label, occurrence[label])] = operation["params"][role]
    return pointers


def generated_validation(planner, runtime, heads, rows, examples, features, output):
    vocab = runtime.vlabench_vocabulary
    reports = {}
    keys = ("target_entity_name", "target_container_name")
    for name in POLICIES:
        trace = {arm: {} for arm in ARMS}
        scores = {}
        input_hashes = {}
        for arm in ARMS:
            folder = output / name / arm
            folder.mkdir(parents=True)
            errors = 0
            with (folder / "scored.jsonl").open("x") as scored, (folder / "plans.jsonl").open("x") as raw:
                audit = PairedReferenceAudit(scored, corrector=lambda x: x)
                for index, row in enumerate(rows, 1):
                    eid = row["episode_id"]
                    bound = neural_context(row, vocab)
                    obs = {"instruction": bound["instruction"], "entities": list(bound["entity_table"]),
                           "images": list(bound["images"])}
                    model_inputs, _ = planner._prepare_inputs_and_boundaries("vlabench", bound, ())
                    h = digest(input_record(planner.processor, bound["_matched_core"], obs, None, model_inputs))
                    if input_hashes.setdefault(eid, h) != h:
                        raise ValueError("planner input changed across validation conditions")
                    x, visible = visual(row, features, planner.device)
                    policy = policy_for(runtime, bound, row, name)
                    planner.free_decoding = False
                    if planner._planning_dfa("vlabench", bound, policy) is not policy:
                        raise ValueError("hard DFA would change before generation")
                    plan, labels, error = [], [], None
                    hook = operation_bindings(planner, heads[arm], x, visible) if arm in heads else nullcontext()
                    try:
                        with hook:
                            plan, labels, _ = graph_decode(planner, runtime, bound, policy)
                        plan, _ = normalize_anonymous_prediction(plan, len(visible), vocab.argument_keys)
                        if not policy.accepts(labels):
                            raise ValueError("generated plan fails compiled DFA")
                    except (ValueError, RuntimeError, KeyError) as exc:
                        if isinstance(exc, torch.cuda.OutOfMemoryError):
                            raise
                        plan, error = [], {"type": type(exc).__name__, "message": str(exc)}
                        errors += 1
                    audit.observe(examples[eid], plan, generation_error=error)
                    reference_labels = target_prefix(row["item"]["target_plan_labels"], vocab).tolist()
                    ref = labels_to_plan(reference_labels, vocab, world=runtime.world.vlabench)
                    truth = plan_pointers(ref, keys)
                    actual = plan_pointers(plan, keys)
                    for slot, pointer in truth.items():
                        if visible[pointer]:
                            trace[arm][(eid, slot)] = actual.get(slot) == pointer
                    raw.write(json.dumps({"episode_id": eid, "input_sha256": h, "labels": labels,
                                          "plan": plan, "generation_error": error}) + "\n")
                    raw.flush()
                    if index % 30 == 0:
                        print(f"[preference-pilot] {name} {arm} {index}/{len(rows)}", flush=True)
                report = audit.report()
            scores[arm] = {**metric_columns(report), "exact": report["corrected"]["strict_plan_match"],
                           "generation_errors": errors, "episodes": len(rows)}
        reports[name] = {"plan": scores, "visible_order_matched_pointer": summarize(trace)}
    freeze(output / "generated_results.json", reports)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    config = read(root / "config.json")
    protocol = read(root / "protocol.json")
    verify(config)
    for path, expected in protocol["input_hashes"].items():
        if sha(path) != expected:
            raise ValueError(f"frozen pilot input changed: {path}")
    save(root / "status.json", {"stage": "preparing"})
    _, (runtime, _, _, splits, _) = build_runtime(config, root / "runtime")
    views, features, feature_manifest = source_data(config, runtime, splits)
    planner, weights = load_planner(config, protocol, runtime)
    vocab = runtime.vlabench_vocabulary
    heads = {
        arm: head_for(planner, feature_manifest["visual_dim"],
                      weights["preference" if arm == "archived_preference" else "grounding"])
        for arm in ARMS if arm != "planner"
    }
    train = subset(views("train", 0, True)[2], TRAIN_PER_TASK)
    validation = views("validation", 0, False)[2]
    generated = subset(validation, GENERATE_PER_TASK)
    scene_bindings = {row["episode_id"]: row for row in read(config["source_observations"])["episodes"]
                      if row["split"] == "train"}
    freeze(root / "split.json", {key: [row["episode_id"] for row in values] for key, values in
                                (("train", train), ("validation", validation), ("generated_validation", generated))})
    with common_prompt(planner):
        save(root / "status.json", {"stage": "caching-source-train"})
        cache, coverage = cache_examples(planner, runtime, train, features, scene_bindings, (SHARED,), root / "train.pt")
        if not sum(n for key, n in coverage.items() if key.startswith("rank_steps_")):
            raise ValueError("no verified legal preference pairs in the training pilot")
        save(root / "status.json", {"stage": "training-heads", "evidence": dict(coverage)})
        train_heads(heads, cache, vocab, planner.device, root)
        del cache
        save(root / "status.json", {"stage": "caching-source-validation"})
        val_cache, val_coverage = cache_examples(planner, runtime, validation, features, None, POLICIES, root / "validation.pt")
        pointer = pointer_validation(heads, val_cache, vocab, planner.device, root)
        save(root / "status.json", {"stage": "decoding-source-validation", "evidence": dict(coverage)})
        full = generated_validation(planner, runtime, heads, generated,
                                    {e.episode_id: e for e in splits["validation"]}, features, root)
    freeze(root / "results.json", {"training_coverage": dict(coverage), "validation_coverage": dict(val_coverage),
                                  "teacher_forced": pointer, "greedy": full, "gain": 4.0, "frozen_epoch": 5})
    save(root / "status.json", {"stage": "complete"})


if __name__ == "__main__":
    main()
