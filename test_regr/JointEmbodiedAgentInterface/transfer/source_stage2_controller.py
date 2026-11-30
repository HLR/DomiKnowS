"""Collect verified source demonstrations for joint Stage 2 controller warm-up."""

import argparse
from pathlib import Path

import numpy as np

from . import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from .protocol import freeze, public_input, read, sha


def trace_contexts(operations, steps):
    from test_regr.VLABenchAgentInterface.world_domain import controller_plan_context

    starts = [operation["start_step"] for operation in operations]
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= steps:
        raise ValueError("expert action segments do not cover the recorded trajectory")
    plan = [{"name": operation["skill"]} for operation in operations]
    contexts = np.empty((steps, 3), dtype=np.int64)
    for index, (start, end) in enumerate(zip(starts, [*starts[1:], steps], strict=True)):
        contexts[start:end] = controller_plan_context(plan, index)
    return contexts


def collect_case(row, target):
    from test_regr.VLABenchAgentInterface.research.collection import ExecutedStepRecorder
    from ..utils.matched_vlabench import expert_plan

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        public = public_input(row)
        plan = expert_plan(env, row["task"], public["entities"])
        recorder = ExecutedStepRecorder(env)
        try:
            result = native.execute(env, row, plan)
        finally:
            recorder.close()
    if not result["success"] or not recorder.steps or result["steps"] != recorder.steps:
        raise RuntimeError(f"verified demonstration replay failed: {row['episode_id']}")
    frames = np.asarray(recorder.frames)
    state = np.asarray(recorder.states, dtype=np.float32)
    actions = np.asarray(recorder.actions, dtype=np.float32)
    if (frames.dtype != np.uint8 or frames.shape != (recorder.steps, 3, 224, 224, 3) or
            state.shape != (recorder.steps, 7) or actions.shape != state.shape or
            not (np.isfinite(state).all() and np.isfinite(actions).all())):
        raise ValueError(f"controller observation or robot-frame action differs: {row['episode_id']}")
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, images=frames, state=state, actions=actions,
                            plan_context=trace_contexts(result["trace"]["operations"], recorder.steps))
    temporary.replace(target)
    return {"episode_id": row["episode_id"], "task": row["task"], "seed": row["seed"],
            "instruction": public["instruction"], "archive": str(target), "sha256": sha(target),
            "steps": recorder.steps, "native_success": True}


def collect(manifest_path, output):
    manifest = read(manifest_path)
    if native.executor_fingerprint() != manifest["executor_sha256"]:
        raise ValueError("collection requires the qualified source executor")
    rows = [row for row in scaleup.verify_manifest(manifest) if row["split"] == "training"]
    output.mkdir(parents=True, exist_ok=True)
    settings = {"manifest": str(manifest_path), "manifest_sha256": sha(manifest_path),
                "executor_sha256": manifest["executor_sha256"], "collector_sha256": sha(__file__),
                "training_ids": [row["episode_id"] for row in rows]}
    freeze(output / "settings.json", settings)
    captures = []
    for index, row in enumerate(rows, 1):
        archive = output / f"episode-{index:03d}.npz"
        record = archive.with_suffix(".json")
        if record.is_file():
            entry = read(record)
            if (entry["episode_id"] != row["episode_id"] or entry["sha256"] != sha(archive)
                    or entry["native_success"] is not True):
                raise ValueError("stored controller demonstration changed")
        else:
            entry = collect_case(row, archive)
            freeze(record, entry)
        captures.append(entry)
        print(f"[joint-controller] demonstration {index}/{len(rows)}: {row['episode_id']} "
              f"({entry['steps']} measured actions)", flush=True)
    freeze(output / "manifest.json", {**settings, "demonstrations": captures})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    collect(args.manifest.resolve(), args.output.resolve())
