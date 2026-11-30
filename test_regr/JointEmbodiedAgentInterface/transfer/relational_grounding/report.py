"""Score matched, independently executed fresh LIBERO scenes."""
import argparse
import json
from pathlib import Path

from ...generalization.libero_protocol import abstract_score
from ..anonymous_grounding.planner_binding.verification_protocol import paired_interval
from ..protocol import episodes, freeze, read, sha

ARMS = ("epoch5", "epoch6", "epoch6-relation")


def index(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    indexed = {row["episode_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate native outcome or planner prediction")
    return indexed


def summarize(root, manifest_path):
    entries = {row["episode_id"]: row for row in episodes(read(manifest_path))}
    calibration = read(manifest_path.parent / "calibration_reuse.json")
    if not calibration["calibration_passed"] or calibration["manifest_sha256"] != sha(manifest_path):
        raise ValueError("native calibration gate does not match the fresh manifest")
    private = {}
    for i, row in entries.items():
        path = row["scoring_private"]
        if sha(path) != row["files"][path]:
            raise ValueError("private scoring reference changed")
        private[i] = read(path)
    evaluated = {}
    for arm in ARMS:
        folder = root / "native" / arm
        predictions_path = folder / "predictions.jsonl"
        predictions = index(predictions_path)
        physical = index(folder / "execution/episodes.jsonl")
        summary = read(folder / "execution/summary.json")
        if predictions.keys() != physical.keys() or predictions.keys() != entries.keys():
            raise ValueError("incomplete confirmation episode coverage")
        if summary["predictions_sha256"] != sha(predictions_path) or any(
            summary[k] != calibration[k] for k in ("manifest_sha256", "executor_source_sha256",
                                                   "bridge_source_sha256", "reset_protocol")
        ):
            raise ValueError("executed inputs or qualified simulator code differ")
        outcomes = {}
        for i, row in predictions.items():
            plan = row["prediction"]
            if plan != physical[i]["prediction"] or physical[i]["steps"] > 1000:
                raise ValueError("executed plan or fixed horizon differs")
            spec = private[i]
            ids = [op["params"]["target_entity_name"] for op in plan if op["name"] == "pick"]
            source = spec["entities"][ids[0]] if len(ids) == 1 and 0 <= ids[0] < len(spec["entities"]) else None
            outcomes[i] = {**abstract_score(plan, spec),
                           "source_correct": source is not None and source in {g[1] for g in spec["goals"]},
                           "success": bool(physical[i]["success"])}
        if sum(r["success"] for r in outcomes.values()) != summary["successes"]:
            raise ValueError("native success summary differs")
        evaluated[arm] = outcomes
    ids = list(entries)
    spatial = [i for i in ids if entries[i]["suite"] == "libero_spatial"]
    stats = {}
    for name, subset in (("overall", ids), ("spatial", spatial)):
        stats[name] = {arm: {
            "episodes": len(subset),
            "physical": sum(evaluated[arm][i]["success"] for i in subset),
            "abstract": sum(evaluated[arm][i]["goal_success"] for i in subset),
            "source_correct": sum(evaluated[arm][i]["source_correct"] for i in subset),
            "valid": sum(evaluated[arm][i]["valid_plan"] for i in subset),
        } for arm in ARMS}
    paired = paired_interval(evaluated["epoch6"], evaluated["epoch6-relation"], ids)
    return {"scores": stats, "epoch6_paired_native": paired,
            "manifest_sha256": sha(manifest_path), "episodes": len(ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.root / "confirmation_results.json", summarize(args.root, args.manifest))


if __name__ == "__main__":
    main()
