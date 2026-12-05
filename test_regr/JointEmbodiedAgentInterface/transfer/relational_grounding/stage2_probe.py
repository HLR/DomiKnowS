"""Replay the source pointer on archived Stage 2 LIBERO Spatial observations."""
import argparse
from pathlib import Path

from ...generalization.executor_policy import pick_place_profile
from .. import source_stage2 as stage
from ..matched_baseline.protocol import common_prompt
from ..protocol import episodes, freeze, read, sha
from ..repair.common import build_runtime, fresh_planner, load_checkpoint
from .pilot import PREFIX
from .report import index


def probe(selection_path, epoch, output, device):
    selection = read(selection_path)
    checkpoint = selection["checkpoints"][str(epoch)]
    manifest = selection["diagnostic_manifest"]
    if sha(manifest) != selection["diagnostic_manifest_sha256"]:
        raise ValueError("diagnostic manifest changed")
    if sha(checkpoint["path"]) != checkpoint["sha256"] or sha(checkpoint["predictions"]) != checkpoint["predictions_sha256"]:
        raise ValueError("diagnostic checkpoint or predictions changed")
    archived = index(Path(checkpoint["predictions"]))
    rows = [row for row in episodes(read(manifest)) if row["suite"] == "libero_spatial"]
    if len(rows) != 50 or len(archived) != 100:
        raise ValueError("expected the archived 50 Spatial and 50 Object episodes")
    output.mkdir(parents=True, exist_ok=False)
    config, _ = stage.checkpoint_record(Path(selection["archive"]), 6)
    _, (runtime, *_) = build_runtime(config, output / "runtime", device)
    planner = fresh_planner(config, runtime, "joint")
    payload = load_checkpoint(checkpoint["path"], planner, "joint", checkpoint["settings_sha256"])
    if payload["epoch"] != epoch:
        raise ValueError("checkpoint epoch differs")
    del payload
    planner.eval()
    traces = []
    with common_prompt(planner):
        for number, row in enumerate(rows, 1):
            decisions = []
            planner.decision_observer = decisions.append
            (record, _, _), = stage.predict(planner, runtime, [row], stage.EXECUTOR, 1, True,
                                            profile=pick_place_profile())
            previous = archived[row["episode_id"]]
            keys = ("input_hash", "policy_hash", "image_sha256", "labels", "prediction", "generation_error")
            if any(record[key] != previous[key] for key in keys):
                raise ValueError(f"archived greedy replay differs for {row['episode_id']}")
            boundaries = [x for x in decisions if x["prefix"] == PREFIX]
            if len(boundaries) > 1:
                raise ValueError("ambiguous initial pick pointer")
            traces.append({"episode_id": row["episode_id"], "input_hash": record["input_hash"],
                           "policy_hash": record["policy_hash"], "decision": next(iter(boundaries), None)})
            if number % 10 == 0:
                print(f"[stage2-pointer-probe] epoch={epoch} {number}/{len(rows)}", flush=True)
    del planner.decision_observer
    freeze(output / "trace.json", {"epoch": epoch, "selection_sha256": sha(selection_path), "rows": traces})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--epoch", type=int, choices=(3, 4, 5), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    probe(args.selection, args.epoch, args.output, args.device)


if __name__ == "__main__":
    main()
