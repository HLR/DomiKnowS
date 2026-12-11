"""Collect reset gripper evidence on the qualified VLABench source simulator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ..protocol import digest, freeze, read, sha
from .audit import PROFILE_VERSION, SafetyProfile, source_fingerprint


def reset_gripper(positive_travel, finger_contacts, spatial_attachments):
    evidence = {"capacity": 1} if positive_travel else {}
    # Contact can be incidental. Only the supported negative observation is
    # certified here, with no external jaw contact or active spatial attachment.
    if positive_travel and not finger_contacts and not spatial_attachments:
        evidence["held"] = None
    return evidence


def capture(row):
    import math
    import mujoco
    from VLABench.robots.single_arm.franka import Franka

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        robot = env.robot
        if type(robot) is not Franka:
            return {"supported": False, "robot": type(robot).__name__}
        physics = env.physics
        model, data = physics.model, physics.data
        finger_ids = {int(physics.bind(g).element_id) for g in robot.gripper_geoms}
        robot_ids = {int(physics.bind(g).element_id) for g in robot.mjcf_model.find_all("geom")}
        joints = [int(physics.bind(robot.mjcf_model.find("joint", f"finger_joint{i}")).element_id)
                  for i in (1, 2)]
        if (len(set(joints)) != 2 or min(joints) < 0 or not finger_ids or min(finger_ids) < 0
                or not finger_ids <= robot_ids):
            raise ValueError("invalid native Franka gripper geometry or finger joints")
        travel = [list(map(float, model.jnt_range[j])) for j in joints]
        positive = all(model.jnt_limited[j] and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
                       and all(math.isfinite(bound) for bound in limits) and limits[0] < limits[1]
                       for j, limits in zip(joints, travel, strict=True))
        contacts = sorted({tuple(sorted((int(contact.geom1), int(contact.geom2)))) for contact in data.contact
                           if ({int(contact.geom1), int(contact.geom2)} & finger_ids)
                           and ({int(contact.geom1), int(contact.geom2)} - robot_ids)})
        attachments = [index for index in range(model.neq) if data.eq_active[index]
                       and model.eq_type[index] in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD)]
        return {"supported": True, "finger_ids": sorted(finger_ids), "finger_travel_m": travel,
                "positive_travel": positive, "external_finger_contacts": contacts,
                "active_spatial_attachments": attachments,
                "gripper": reset_gripper(positive, contacts, attachments)}


def capture_isolated(row):
    # dm_control's rendering workers are process scoped. Start each repeated
    # reset from a fresh native process, as the Stage 2 scorer does.
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / "measurement.json"
        command = ("import json, sys\n"
                   f"from {__package__}.gripper_evidence import capture, freeze\n"
                   "freeze(sys.argv[1], capture(json.load(sys.stdin)))\n")
        subprocess.run([sys.executable, "-c", command, str(output)], check=True,
                       input=json.dumps(row), text=True, timeout=120)
        return read(output)


def repeated_capture(row):
    observed = capture_isolated(row)
    if observed != capture_isolated(row):
        raise ValueError(f"gripper measurements differ across repeated resets: {row['episode_id']}")
    print(f"[gripper-evidence] verified reset {row['episode_id']}", flush=True)
    return observed


def collect(request_path, output, *, workers=1):
    if workers < 1:
        raise ValueError("gripper collection requires a positive worker count")
    request = read(request_path)
    manifest_path = request["manifest"]
    if request["manifest_sha256"] != sha(manifest_path) or request["split"] not in ("training", "validation"):
        raise ValueError("gripper evidence requires a frozen source training or validation request")
    manifest = read(manifest_path)
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("gripper evidence requires the qualified source simulator")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    selected = {job["episode_id"] for job in request["jobs"]}
    rows = [row for row in verify(manifest) if row["split"] == request["split"] and row["episode_id"] in selected]
    if not selected or selected != {row["episode_id"] for row in rows}:
        raise ValueError("gripper evidence request includes unavailable resets")
    settings = {"request_sha256": sha(request_path), "manifest_sha256": sha(manifest_path),
                "executor_sha256": manifest["executor_sha256"], "source_sha256": source_fingerprint()}
    profile = {"version": PROFILE_VERSION, "scenes": {}}
    captured = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        captures = list(pool.map(repeated_capture, rows))
    for row, observed in zip(rows, captures, strict=True):
        identity = row["episode_id"]
        captured[identity] = observed
        if observed.get("gripper"):
            profile["scenes"][identity] = {
                "scene_sha256": row["scene_sha256"], "gripper": observed["gripper"],
                "gripper_source": f"repeated qualified Franka reset observation {digest([settings, identity, observed])}",
            }
    SafetyProfile(profile)
    freeze(output / "profile.json", profile)
    freeze(output / "receipt.json", {**settings, "scenes": captured,
                                    "profile_sha256": sha(output / "profile.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    collect(args.request, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
