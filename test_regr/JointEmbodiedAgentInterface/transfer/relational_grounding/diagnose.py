"""Trace the same pick boundary on two archived LIBERO checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from ...generalization.executor_policy import EXECUTOR, bind_plan_policy, pick_place_profile
from ..fresh_metadata.train import FORMAT
from ..matched_baseline.evaluate import input_record
from ..matched_baseline.protocol import common_prompt
from ..protocol import digest, episodes, freeze, public_input, read, sha
from ..repair.common import build_runtime, fresh_planner, graph_decode
from ..repair.input_protocol import constraint_context, generation_context
from ..repair.protocol import verify


def load_planner(config, protocol, runtime):
    path = protocol["checkpoint"]
    if sha(path) != protocol["checkpoint_sha256"]:
        raise ValueError("checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["format"], state["epoch"], state["settings_sha256"]) != (
        FORMAT, protocol["epoch"], protocol["training_settings_sha256"]
    ):
        raise ValueError("checkpoint ancestry differs")
    planner = fresh_planner(config, runtime, "joint")
    names = {name for name, _ in planner.named_parameters()
             if "lora_" in name or name.startswith("label_heads.")}
    if set(state["planner"]) != names:
        raise ValueError("checkpoint planner layout differs")
    result = planner.load_state_dict(state["planner"], strict=False)
    if result.unexpected_keys or names.intersection(result.missing_keys):
        raise ValueError("checkpoint weights did not load")
    return planner.requires_grad_(False).eval()


def archived_predictions(root):
    path = root / "libero/shared/predictions.jsonl"
    summary = read(path.parent / "execution/summary.json")
    if sha(path) != summary["predictions_sha256"]:
        raise ValueError("archived plans differ from executed plans")
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    result = {row["episode_id"]: row for row in rows}
    if len(result) != len(rows) or len(result) != 100:
        raise ValueError("archived episode coverage differs")
    return result


@torch.inference_mode()
def case(planner, runtime, episode, archived):
    vocab = runtime.vlabench_vocabulary
    public = public_input(episode)
    bound = generation_context(public, vocab)
    inputs, _ = planner._prepare_inputs_and_boundaries("vlabench", bound, ())
    input_hash = digest(input_record(planner.processor, bound["_matched_core"], public, None, inputs))
    if input_hash != archived["input_hash"]:
        raise ValueError("replayed image/prompt inputs differ from the archived evaluation")
    policy = bind_plan_policy(EXECUTOR, vocab, 12, constraint_context(public), pick_place_profile())
    decisions = []
    planner.decision_observer = decisions.append
    try:
        plan, labels, _ = graph_decode(planner, runtime, bound, policy)
    finally:
        del planner.decision_observer
    if plan != archived["prediction"] or labels != archived["labels"]:
        raise ValueError(f"cached greedy replay differs for {episode['episode_id']}")
    decision, = (item for item in decisions
                 if item["prefix"] == ["skill:pick", "arg:target_entity_name"])
    record = {"episode_id": episode["episode_id"], "input_hash": input_hash,
              "prefix": decision["prefix"], "chosen": decision["chosen"],
              "allowed_logits": {key: decision["unmasked_logits"][key] for key in decision["allowed"]},
              "policy_bias": decision.get("log_bias", {}), "labels": labels}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read(args.archive / "config.json")
    protocol = read(args.archive / "protocol.json")
    verify(config)
    manifest = protocol["external_manifest"]
    if sha(manifest) != protocol["hashes"][manifest]:
        raise ValueError("diagnostic manifest changed")
    split = [episode for episode in episodes(read(manifest)) if episode["suite"] == "libero_spatial"]
    archive = archived_predictions(args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    _, (runtime, *_unused) = build_runtime(config, args.output / "runtime", "cuda:0")
    planner = load_planner(config, protocol, runtime)
    rows = []
    with common_prompt(planner):
        for i, episode in enumerate(split, 1):
            rows.append(case(planner, runtime, episode, archive[episode["episode_id"]]))
            if i % 10 == 0:
                print(f"[spatial-logit-probe] epoch {protocol['epoch']} {i}/{len(split)}", flush=True)
    freeze(args.output / "trace.json", {
        "epoch": protocol["epoch"], "checkpoint_sha256": protocol["checkpoint_sha256"],
        "source_sha256": sha(__file__), "manifest_sha256": sha(manifest),
        "split": "historical diagnosis only", "rows": rows,
    })


if __name__ == "__main__":
    main()
