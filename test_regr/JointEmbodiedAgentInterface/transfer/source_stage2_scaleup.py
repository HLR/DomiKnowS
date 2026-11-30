"""Prepare and score a fresh executor-qualified source simulator split."""

import argparse
from pathlib import Path

from . import source_stage2_rollout as native
from .protocol import digest, freeze, public_input, read, sha


PROTOCOL = "source-native-skills-scaleup-v1"
SCENES_PER_TASK = 12
MAX_ATTEMPTS = 72
SPLITS = ("training", "validation")


def fingerprints(row):
    public = public_input(row)
    return {("seed", row["seed"]), ("scene", row["scene_sha256"]),
            *(("image", row["files"][path]) for path in public["images"])}


def verify_controls(decision):
    if (decision["correct"]["success"] is not True or
            decision["wrong_source"]["success"] is not False):
        raise ValueError("source scale-up lacks independent correct / wrong-source controls")


def verify_manifest(manifest):
    if (manifest["protocol"] != PROTOCOL or manifest["horizon"] != native.HORIZON or
            manifest["scenes_per_task"] != SCENES_PER_TASK):
        raise ValueError("source scale-up protocol differs")
    previous_path = manifest["excluded_pilot"]
    if sha(previous_path) != manifest["excluded_pilot_sha256"]:
        raise ValueError("excluded source pilot manifest changed")
    previous = read(previous_path)
    reserved = set().union(*(fingerprints(row) for row in native.verify_manifest(previous)))
    if manifest["executor_sha256"] != previous["executor_sha256"]:
        raise ValueError("source scale-up must retain the qualified executor")
    fresh = manifest["episodes"]
    if (len(fresh) != len(native.TASKS) * len(SPLITS) * SCENES_PER_TASK or
            len({row["episode_id"] for row in fresh}) != len(fresh) or
            any(sum(r["task"] == task and r["split"] == split for r in fresh) != SCENES_PER_TASK
                for task in native.TASKS for split in SPLITS)):
        raise ValueError("source scale-up requires complete balanced cohorts")
    for row in fresh:
        identity = fingerprints(row)
        if identity & reserved:
            raise ValueError("source scale-up episodes overlap a pilot or each other")
        reserved.update(identity)
    if sha(manifest["qualification"]) != manifest["qualification_sha256"]:
        raise ValueError("source scale-up qualification changed")
    audit = read(manifest["qualification"])
    if (audit["executor_sha256"] != manifest["executor_sha256"] or
            audit["excluded_pilot_sha256"] != manifest["excluded_pilot_sha256"]):
        raise ValueError("source scale-up qualification provenance differs")
    expected = {row["episode_id"]: row for row in fresh}
    accepted = {}
    for decision in audit["attempts"]:
        if not decision["accepted"]:
            continue
        row = decision["episode"]
        key = row["episode_id"]
        if key in accepted:
            raise ValueError("source scale-up has duplicate accepted controls")
        verify_controls(decision)
        accepted[key] = row
    if accepted != expected:
        raise ValueError("source scale-up controls do not exactly cover the frozen cases")
    return fresh


def qualify_candidate(folder, candidate, occupied):
    from dm_control.rl.control import PhysicsError

    decision = {"candidate": candidate, "accepted": False}
    phase = "initial_scene"
    try:
        with native.scene(candidate["task"], candidate["seed"]) as env:
            public, images = native.observation(env)
            paths = [folder / f"view{i}.png" for i in range(len(images))]
            for path, img in zip(paths, images, strict=True):
                if path.exists():
                    if path.read_bytes() != img:
                        raise ValueError(f"unfinished source image differs: {path}")
                else:
                    path.write_bytes(img)
            generation = folder / "generation_input.json"
            freeze(generation, {**public, "images": list(map(str, paths))})
            row = {**candidate, "scene_sha256": native.fingerprint(env),
                   "generation_input": str(generation),
                   "files": {str(path): sha(path) for path in (*paths, generation)}}
            decision["episode"] = row
            try:
                correct, wrong = native.controls(row, env, public["entities"])
            except ValueError as error:
                if "no same-kind wrong-source control" not in str(error):
                    raise
                return {**decision, "reason": "no_wrong_source_control"}
        if fingerprints(row) & occupied:
            return {**decision, "reason": "overlap"}
        phase = "correct_control"
        decision["correct"] = native.control(row, correct)
        if not decision["correct"]["success"]:
            return {**decision, "wrong_source": None, "reason": "executor_positive_failed"}
        phase = "wrong_source_control"
        decision["wrong_source"] = native.control(row, wrong)
    except PhysicsError as error:
        return {**decision, "reason": "simulator_physics_error", "phase": phase, "error": str(error)}
    if decision["wrong_source"]["success"]:
        return {**decision, "reason": "wrong_source_succeeded"}
    return {**decision, "accepted": True}


def prepare(output, previous_path, seed, *, resume=False):
    previous = read(previous_path)
    occupied = set().union(*(fingerprints(row) for row in native.verify_manifest(previous)))
    executor = native.executor_fingerprint()
    if executor != previous["executor_sha256"]:
        raise ValueError("the installed executor differs from the qualified pilot")
    if resume and not (output / "sampling_plan.json").is_file():
        raise ValueError("source preparation resume requires the original sampling plan")
    output.mkdir(parents=True, exist_ok=resume)
    plan = {"seed": seed, "per_task": SCENES_PER_TASK, "max_attempts": MAX_ATTEMPTS,
            "tasks": native.TASKS, "splits": SPLITS, "executor_sha256": executor,
            "excluded_pilot_sha256": sha(previous_path),
            "admission": "independent native expert succeeds and same-kind wrong source fails"}
    freeze(output / "sampling_plan.json", plan)
    attempts, qualified = [], []
    for split in SPLITS:
        for task in native.TASKS:
            count = 0
            for attempt in range(MAX_ATTEMPTS):
                if count == SCENES_PER_TASK:
                    break
                identity = f"vlabench/{task}/scaleup-{split}-{attempt:03d}"
                reset = int(digest([PROTOCOL, seed, identity])[:8], 16)
                folder = output / identity
                candidate = {"episode_id": identity, "task": task, "split": split, "seed": reset}
                proof = folder / "control.json"
                cached = proof.is_file()
                if cached:
                    decision = read(proof)
                    record = decision.get("episode", decision.get("candidate"))
                    if record is None or any(record[key] != value for key, value in candidate.items()):
                        raise ValueError(f"source preparation candidate changed: {identity}")
                else:
                    folder.mkdir(parents=True, exist_ok=resume)
                    decision = qualify_candidate(folder, candidate, occupied)
                if decision["accepted"]:
                    verify_controls(decision)
                    row = decision["episode"]
                    evidence = fingerprints(row)
                    if evidence & occupied:
                        raise ValueError(f"accepted source preparation candidate overlaps: {identity}")
                    qualified.append(row)
                    occupied.update(evidence)
                    count += 1
                attempts.append(decision)
                if not cached:
                    freeze(proof, decision)
                print(f"[source-scaleup] {split} {task} attempt {attempt + 1}: {count}/{SCENES_PER_TASK} qualified",
                      f"({decision.get('reason', 'accepted')}{', resumed' if cached else ''})", flush=True)
            if count != SCENES_PER_TASK:
                raise RuntimeError(f"source controls exhausted for {split} {task} ({count}/{SCENES_PER_TASK})")
    proof = output / "qualification.json"
    freeze(proof, {**plan, "attempts": attempts})
    manifest = {"protocol": PROTOCOL, "horizon": native.HORIZON, "executor_sha256": executor,
                "excluded_pilot": str(previous_path.resolve()), "excluded_pilot_sha256": sha(previous_path),
                "scenes_per_task": SCENES_PER_TASK, "episodes": qualified,
                "qualification": str(proof), "qualification_sha256": sha(proof)}
    verify_manifest(manifest)
    freeze(output / "manifest.json", manifest)


def execute_rollout(row, prediction):
    from dm_control.rl.control import PhysicsError

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        try:
            return native.execute(env, row, prediction)
        except PhysicsError as error:
            return {"success": False, "steps": None, "termination_reason": "simulator_physics_error",
                    "trace": {"error": str(error)}}


def rollout(request, result):
    data = read(request)
    if sha(data["manifest"]) != data["manifest_sha256"] or data["split"] not in SPLITS:
        raise ValueError("source scale-up request manifest or split differs")
    manifest = read(data["manifest"])
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("source scale-up executor changed")
    rows = {row["episode_id"]: row for row in verify_manifest(manifest) if row["split"] == data["split"]}
    results = [{"rollout_id": job["rollout_id"], **execute_rollout(rows[job["episode_id"]], job["prediction"])}
               for job in data["jobs"]]
    freeze(result, {"request_sha256": sha(request), "rollouts": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    select = commands.add_parser("prepare")
    select.add_argument("--previous", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--resume", action="store_true")
    execute = commands.add_parser("rollout")
    execute.add_argument("--request", type=Path, required=True)
    execute.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output.resolve(), args.previous.resolve(), args.seed, resume=args.resume)
    else:
        rollout(args.request, args.result)


if __name__ == "__main__":
    main()
