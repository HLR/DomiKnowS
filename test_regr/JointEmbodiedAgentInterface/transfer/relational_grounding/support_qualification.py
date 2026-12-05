"""Qualify the unchanged support head on a disjoint, source-only split."""
import argparse
from pathlib import Path
import shutil

import torch

from ..matched_baseline.protocol import common_prompt
from ..protocol import freeze, read, sha
from .head import request
from .support_head import FORMAT, SupportHead, SupportObserver, planner_at_epoch3, source_metrics
from .support_pairs import support_label


def input_hashes(rows):
    return {value for row in rows for value in row["files"].values()}


def useful_decisions(metrics):
    return metrics["correct_covered"] + metrics["ambiguous_cases"] - metrics["false_ambiguous_activations"]


def qualify(args):
    import test_regr.JointEmbodiedAgentInterface.transfer.relational_grounding.support_head as implementation

    selection = read(args.selection)
    proof = read(args.head.parent / "validation.json")
    weights = torch.load(args.head, map_location="cpu", weights_only=True)
    if (proof["implementation_sha256"] != sha(implementation.__file__)
            or proof["head_sha256"] != sha(args.head) or weights["format"] != FORMAT
            or proof["source_manifest_sha256"] != sha(args.training)
            or proof["threshold"] is None or proof["threshold"] != weights["threshold"]
            or weights["epoch3_sha256"] != selection["checkpoints"]["3"]["sha256"]):
        raise ValueError("qualification requires the original frozen head and threshold")
    source, fresh = read(args.training), read(args.manifest)
    records = fresh["cases"]
    if fresh["counts"] != {"qualification": 80} or any(row["split"] != "qualification" for row in records):
        raise ValueError("expected 32 unseen source pairs and 16 unseen ambiguous cases")
    if input_hashes(source["cases"]) & input_hashes(records):
        raise ValueError("source training and qualification images overlap")
    args.output.mkdir(parents=True, exist_ok=False)
    planner, _ = planner_at_epoch3(selection, args.output, args.device)
    head = SupportHead(weights["width"]).eval()
    head.load_state_dict(weights["weights"], strict=True)
    observer = SupportObserver(planner)
    new, base = [], []
    with torch.no_grad(), common_prompt(planner):
        for n, row in enumerate(records, 1):
            public = row["public"]
            if any(sha(path) != row["files"][path] for path in public["images"]):
                raise ValueError("qualification RGB or anonymous tag image changed")
            if support_label(row["private"]["geometry"]) != row["private"]["target"]:
                raise ValueError("qualification target is inconsistent with source geometry")
            query = request(public["instruction"])
            if query is None or query.relation != "on":
                raise ValueError("expected a support-relation instruction")
            features, logits = observer.features(public["images"], query, public["candidate_ids"])
            new.append(head(features))
            base.append(logits)
            if n % 20 == 0:
                print(f"[support-qualification] {n}/{len(records)}", flush=True)
    torch.save({"case_ids": [row["episode_id"] for row in records],
                "head_logits": torch.stack(new), "native_logits": torch.stack(base)}, args.output / "logits.pt")
    result = source_metrics(records, torch.stack(new), weights["threshold"])
    baseline = source_metrics(records, torch.stack(base), 0.)
    passed = (result["covered"] >= 24 and result["correct_covered"] / result["covered"] >= .85
              and result["both_scenes_correct"] / result["pair_count"] >= .60
              and result["false_ambiguous_activations"] <= 3
              and useful_decisions(result) > useful_decisions(baseline))
    shutil.copyfile(args.head, args.output / "head.pt")
    report = {**proof, "qualified": passed, "initial_validation": proof["validation"],
              "original_gate_passed": proof["qualified"], "qualification_manifest_sha256": sha(args.manifest),
              "qualification_implementation_sha256": sha(__file__), "validation": result,
              "native_observer_validation": baseline, "qualification_logits_sha256": sha(args.output / "logits.pt"),
              "decision_utility": {"head": useful_decisions(result), "native": useful_decisions(baseline)}}
    freeze(args.output / "validation.json", report)
    print(f"[support-qualification] {report}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "training", "manifest", "head", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    qualify(cli.parse_args())


if __name__ == "__main__":
    main()
