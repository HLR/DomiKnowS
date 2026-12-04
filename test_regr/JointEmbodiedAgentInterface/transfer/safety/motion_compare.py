"""Check replay parity and summarize measurements added by the solver sampler."""

import argparse
from collections import Counter, defaultdict
from math import hypot
from pathlib import Path

from ..protocol import freeze, read, sha


FRAME_FIELDS = ("frame", "phase", "operation", "prefix_sha256", "action", "subject", "destination",
                "command_sha256", "state_sha256", "integration_state_sha256")


def frame_signature(capture):
    return [tuple(row[field] for field in FRAME_FIELDS) for row in capture["motion"]]


def position_flags(capture):
    return {row["frame"] for row in capture["motion"] if row["facts"]["joint_positions_ok"] is False}


def measurements(capture):
    joint_fields = ("joint_positions", "joint_velocities", "joint_accelerations")
    joints = capture["samples"][0]["joints"]
    summary = {joint["name"]: {"native_joint_type": joint["type"], "native_range": joint["limits"],
                              "out_of_range_samples": 0, "max_out_of_range": 0.0,
                              "peak_abs_velocity": None, "peak_abs_acceleration": None} for joint in joints}
    contacts = {}
    for interval in capture["integration_intervals"]:
        for sample in interval["samples"]:
            for index, values in enumerate(zip(*(sample[key] for key in joint_fields), strict=True)):
                position, velocity, acceleration = values
                joint = summary[joints[index]["name"]]
                bounds = joint["native_range"]
                if position is not None and bounds is not None and None not in bounds:
                    low, high = bounds
                    excess = max(low - position, position - high, 0)
                    joint["out_of_range_samples"] += int(excess > 0)
                    joint["max_out_of_range"] = max(joint["max_out_of_range"], excess)
                for key, value in (("peak_abs_velocity", velocity), ("peak_abs_acceleration", acceleration)):
                    if value is not None:
                        joint[key] = abs(value) if joint[key] is None else max(joint[key], abs(value))
            for row in sample["robot_contacts"]:
                if row["force_n"] is None:
                    continue
                pair = tuple(sorted((geom if geom is not None else f"geom {i}")
                                    for geom, i in zip(row["geom_names"], row["geom_ids"], strict=True)))
                magnitude = hypot(*row["force_n"])
                if pair not in contacts or magnitude > contacts[pair]["peak_force_n"]:
                    contacts[pair] = {"geoms": list(pair), "peak_force_n": magnitude, "frame": interval["frame"],
                                      "integration_start_s": sample["start_s"]}
    return summary, sorted(contacts.values(), key=lambda row: (-row["peak_force_n"], row["geoms"]))


def _captures(directory):
    receipt_path = directory / "receipt.json"
    receipt = read(receipt_path)
    rows = {row["rollout_id"]: row for row in receipt["rollouts"]}
    if not rows or len(rows) != len(receipt["rollouts"]):
        raise ValueError("motion replay receipts require unique rollout identities")
    return receipt, rows


def _load_capture(row):
    path = row["measurement"]
    if sha(path) != row["measurement_sha256"]:
        raise ValueError("motion replay artifact changed after collection")
    return read(path)


def compare(control_directory, solver_directory):
    control, controls = _captures(control_directory)
    solver, solvers = _captures(solver_directory)
    identity_fields = ("request_sha256", "manifest_sha256", "executor_sha256", "mujoco")
    if controls.keys() != solvers.keys() or any(control[key] != solver[key] for key in identity_fields):
        raise ValueError("control and solver replays require the same qualified request")
    results, totals = [], Counter()
    for key, candidate in solvers.items():
        reference = controls[key]
        if any(reference[field] != candidate[field] for field in
               ("episode_id", "plan_sha256", "native_success", "termination")):
            raise ValueError(f"native replay outcome or proposal differs: {key}")
        old, new = _load_capture(reference), _load_capture(candidate)
        if old["steps"] != new["steps"] or frame_signature(old) != frame_signature(new):
            raise ValueError(f"solver sampling changed the control-frame execution trace: {key}")
        boundary_flags, solver_flags = position_flags(old), position_flags(new)
        only_solver = solver_flags - boundary_flags
        if boundary_flags - solver_flags:
            raise ValueError(f"an observed control-boundary violation disappeared: {key}")
        intervals = new["integration_intervals"]
        commands = [(row["frame"], row["command_sha256"]) for row in new["motion"] if row["phase"] == "before"]
        if (len(commands) != new["steps"]
                or [(row["frame"], row["command_sha256"]) for row in intervals] != commands):
            raise ValueError(f"integration intervals differ from control commands: {key}")
        joints, contacts = measurements(new)
        counts = {"commands": new["steps"], "complete_intervals": sum(row["complete"] for row in intervals),
                  "solver_samples": sum(len(row["samples"]) for row in intervals),
                  "boundary_flags": len(boundary_flags), "solver_flags": len(solver_flags),
                  "interior_only_flags": len(only_solver)}
        totals.update(counts)
        results.append({"episode_id": candidate["episode_id"], "native_success": candidate["native_success"],
                        **counts, "interior_only_frame_ids": sorted(only_solver),
                        "joints": joints, "contacts_by_peak": contacts})
    return {"control_receipt_sha256": sha(control_directory / "receipt.json"),
            "solver_receipt_sha256": sha(solver_directory / "receipt.json"),
            "comparison_source_sha256": sha(__file__),
            "exact_control_parity": True, "totals": dict(totals), "rollouts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.control, args.solver)
    freeze(args.output, result)
    print(result["totals"], flush=True)


if __name__ == "__main__":
    main()
