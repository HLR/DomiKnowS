"""Validate a saved Fresh Metadata or interleaved Joint planner snapshot."""

import argparse
import json
from pathlib import Path

from ..matched_baseline.protocol import common_prompt
from ..protocol import freeze, read, sha
from ..repair.common import build_runtime, fresh_planner, seed
from ..repair.protocol import verify
from .checkpoint import FORMAT, load_planner_snapshot
from .train import source_data, status, validate


def validate_snapshot(run_root: Path, epoch: int, output: Path) -> dict:
    """Run the frozen source validation protocol on a saved overall epoch."""
    if epoch < 1:
        raise ValueError("epoch must be a positive overall epoch number")
    run_root = Path(run_root)
    output = Path(output)
    config_file = run_root / "config.json"
    settings_file = run_root / "settings.json"
    snapshot = run_root / f"joint_epoch_{epoch:03d}.pt"
    if not snapshot.is_file():
        raise FileNotFoundError(f"snapshot is unavailable: {snapshot}")
    record = read(snapshot.with_suffix(".json"))
    if (record["format"], record["epoch"]) != (FORMAT, epoch):
        raise ValueError("snapshot sidecar does not match the Fresh Metadata format or epoch")
    settings = read(settings_file)
    if settings["config_sha256"] != sha(config_file):
        raise ValueError("training configuration differs from the saved settings")
    config = read(config_file)
    verify(config)

    output.mkdir(parents=True, exist_ok=False)
    seed()
    _, (runtime, _, eai_valid, splits, _) = build_runtime(config, output)
    views, _, _ = source_data(config, runtime, splits)
    canonical = views("validation", 0, False)[2]
    permuted = views("validation", 0, True)[2]
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"), {
        **record, "path": str(snapshot), "settings_sha256": sha(settings_file),
    })
    with common_prompt(planner):
        metrics = validate(planner, runtime, canonical, permuted, splits["validation"], eai_valid, output, epoch)

    report = {**metrics, "checkpoint": str(snapshot.absolute()), "checkpoint_sha256": record["sha256"]}
    freeze(output / "report.json", report)
    status(output, "validation-complete", epoch=epoch)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="training directory with config, settings and snapshots")
    parser.add_argument("--epoch", type=int, required=True, help="overall epoch number in joint_epoch_NNN.pt")
    parser.add_argument("--output", type=Path, required=True, help="new validation output directory")
    args = parser.parse_args(argv)
    if args.epoch < 1:
        parser.error("--epoch must be a positive overall epoch number")
    print(json.dumps(validate_snapshot(args.run_root, args.epoch, args.output), indent=2))


if __name__ == "__main__":
    main()
