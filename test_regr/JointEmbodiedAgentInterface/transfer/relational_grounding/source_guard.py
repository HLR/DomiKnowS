"""Check the frozen repair on the real VLABench validation cases it can affect."""
import argparse
import json
from pathlib import Path

import torch

from test_regr.VLABenchAgentInterface.planning_metrics import PlanningMetrics

from ...utils.paired_references import PairedReferenceAudit
from ...utils.planner_context import planner_context
from ..anonymous_grounding.train import records_for
from ..fresh_metadata.train import neural_context
from ..matched_baseline.protocol import common_prompt
from ..protocol import freeze, read, sha
from ..repair.common import build_runtime
from ..repair.protocol import verify
from .diagnose import load_planner
from .head import FORMAT, RelationHead, request
from .pilot import VisualObserver, preference, relation_correction, traced_plan
from .report import index


def collect_source(archive, head_path, output):
    baseline = index(output / "baseline.jsonl")
    repaired = index(output / "relation.jsonl")
    trace = index(output / "trace.jsonl")
    config = read(archive / "config.json")
    manifest = read(config["source_observations"])
    valid = {r["episode_id"] for r in manifest["episodes"] if r["split"] == "validation"}
    if (len(valid) != 450 or baseline.keys() != repaired.keys() or trace.keys() != baseline.keys()
            or not baseline.keys() <= valid):
        raise ValueError("source guard episode coverage differs")
    for identity, row in baseline.items():
        other = repaired[identity]
        if (row["input_fingerprint"] != other["input_fingerprint"]
                or row["corrected"]["reference"] != other["corrected"]["reference"]
                or row["prediction"] != trace[identity]["baseline"]
                or other["prediction"] != trace[identity]["repair"]):
            raise ValueError("source guard paired inputs, references or predictions changed")
    metrics = {}
    for name, records in (("baseline", baseline), ("relation", repaired)):
        accumulator = PlanningMetrics()
        for row in records.values():
            accumulator.update(row["corrected"]["scores"], task=row["task"], dimension=row["dimension"])
        if records:
            results = accumulator.result()
            metrics[name] = {"progress_score": results["overall"]["score"],
                             "exact": sum(r["corrected"]["strict_plan_match"] for r in records.values()) / len(records),
                             "dimension_scores": {k: value for k, value in
                                results["official_mapping"]["legacy_total_score_by_dimension"].items()
                                if value is not None}}
    freeze(output / "summary.json", {"validation": len(valid), "supported_requests": len(trace),
        "biased": sum(bool(r["preference"]) for r in trace.values()),
        "changed": sum(r["baseline"] != r["repair"] for r in trace.values()), "metrics": metrics,
        "head_sha256": sha(head_path),
        "file_hashes": {name: sha(output / name) for name in ("baseline.jsonl", "relation.jsonl", "trace.jsonl")}})


def check_source(archive, head_path, output):
    config, protocol = (read(archive / f"{name}.json") for name in ("config", "protocol"))
    verify(config)
    checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
    proof = read(head_path.parent / "validation.json")
    if (checkpoint["format"] != FORMAT or checkpoint["epoch_6_sha256"] != protocol["checkpoint_sha256"]
            or not proof["qualified"] or proof["head_sha256"] != sha(head_path)):
        raise ValueError("source guard requires the fixed qualified head")
    head = RelationHead().eval()
    head.load_state_dict(checkpoint["weights"], strict=True)
    output.mkdir(parents=True, exist_ok=False)
    _, (runtime, _, _, splits, _) = build_runtime(config, output / "runtime", "cuda:0")
    observations = read(config["source_observations"])
    if not observations["complete"] or observations["test_used"] or observations["references_read"]:
        raise ValueError("source validation input provenance differs")
    examples = splits["validation"]
    bindings = {r["episode_id"]: r for r in observations["episodes"] if r["split"] == "validation"}
    if set(bindings) != {e.episode_id for e in examples} or len(examples) != 450:
        raise ValueError("source validation IDs differ")
    _, _, rows = records_for(runtime, examples, bindings, dict.fromkeys(bindings), epoch=0, augmented=False)
    planner = load_planner(config, protocol, runtime)
    vocab = runtime.vlabench_vocabulary
    observer = VisualObserver(planner)
    with common_prompt(planner), (output / "baseline.jsonl").open("x") as before, (
        output / "relation.jsonl"
    ).open("x") as after, (output / "trace.jsonl").open("x") as trace:
        baseline = PairedReferenceAudit(before, corrector=lambda x: x)
        repaired = PairedReferenceAudit(after, corrector=lambda x: x)
        for example, row in zip(examples, rows):
            context = neural_context(row, vocab)
            if request(context["instruction"]) is None:
                continue
            record = bindings[example.episode_id]
            if any(sha(p) != record["files"][str(p)] for p in context["images"]):
                raise ValueError("source validation image changed")
            public = {"instruction": context["instruction"], "images": context["images"],
                      "visible_entity_ids": sorted({m["id"] for m in record["binding"]["markers"]})}
            policy = runtime.dfa_for("vlabench", planner_context("vlabench", row["item"]))
            plan, _, decision = traced_plan(planner, runtime, context, policy)
            delta, evidence = relation_correction(observer, head, checkpoint["thresholds"], public, decision)
            corrected = plan
            if delta:
                with preference(policy, {vocab.label_for_token(k): v for k, v in delta.items()}):
                    corrected, _, _ = traced_plan(planner, runtime, context, policy)
            baseline.observe(example, plan)
            repaired.observe(example, corrected)
            trace.write(json.dumps({"episode_id": example.episode_id, "baseline": plan, "repair": corrected,
                                    "preference": delta, "evidence": evidence}) + "\n")
    collect_source(archive, head_path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    run = collect_source if args.collect else check_source
    run(args.archive, args.head, args.output)


if __name__ == "__main__":
    main()
