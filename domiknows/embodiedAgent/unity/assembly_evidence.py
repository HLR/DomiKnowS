"""Per-reset fixture observations for the calibrated reconstruction.

A diagnostic capture may contradict clearance, but can never supply a
positive motion or transfer predicate without a matching physical trial.
"""

import json
import re
from collections import defaultdict


def targets(command):
    return re.findall(r"<(\w+)> \((?:\d+\.)?(\d+)\)", command)


def attach(operations, records):
    seen = set()
    for trial in records:
        if trial.get("source") != "detail" or not trial.get("audit"):
            continue
        key = trial["plan"], str(trial["index"])
        if key in seen:
            raise ValueError("Duplicate fixture detail")
        seen.add(key)
        plan = operations.get(key[0], {}).get("operations", {})
        op = plan.get(key[1])
        if not op:
            continue
        if (
            trial["command"] != op["command"]
            or trial.get("diagnostic_only") is not True
        ):
            raise ValueError("Mismatched fixture detail")
        fixture, owner = targets(op["command"])[0]
        if owner != str(trial["owner"]):
            raise ValueError("Mismatched fixture owner")
        labels = defaultdict(list)
        for mesh in trial.get("meshes", []):
            fields = mesh.split("\t")
            if len(fields) >= 5 and fields[0] == "asset-mesh":
                labels[fields[1]].append(fields[4])
        proof = {
            "owner": owner,
            "fixture": fixture,
            "reset": trial["reset"],
            "audit": trial["audit"],
            "native": targets(trial["native"]),
            "meshes": sorted(set(labels[owner])),
            "missing_switch": trial.get("missing_switch", False),
        }
        if "surface" in trial:
            surface = trial["surface"]
            samples = surface["samples"]
            if (
                str(surface["owner"]) != owner
                or surface["audit"] != trial["audit"]
                or len(samples) < 2
                or surface["crossing_frames"] != sum(s[2] > 0 for s in samples)
                or surface["clearance_bounded"] != (not any(s[1] for s in samples))
            ):
                raise ValueError("Unbound or inconsistent mesh measurement")
            proof["surface"] = surface
        op["assembly_observation"] = proof


def include(root, output):
    path = root.parent.parent / "asset-trials.jsonl"
    if path.exists():
        with path.open() as stream:
            attach(output, map(json.loads, stream))
    results = path.with_name("insert-trials.jsonl")
    if results.exists():
        with results.open() as stream:
            for record in map(json.loads, stream):
                op = output.get(record["plan"], {}).get("operations", {}).get(str(record["index"]), {})
                proof = op.get("assembly_observation")
                if not proof:
                    continue
                if (record.get("diagnostic_only") is not True or "insert_screen" in proof
                    or any(record.get(k) != proof[k] for k in ("owner","reset","audit","fixture"))):
                    raise ValueError("Unbound insert trial")
                # A virtual bench dose never supplies an article grade or native mass reading.
                proof["insert_screen"] = {
                    "diagnostic_only": True, "trace":record.get("trace"),
                    "component":record.get("component"), "blocker":record.get("blocker"),
                    "conflicts":record.get("port_conflicts"), "sweep":record.get("sweep"),
                    "bench_captures":sum(bool(t["stable"] and t["balance"] and not t["spill"])
                                         for t in record.get("doses",[])),
                }


def sweep_conflict(op, reset):
    observation = op.get("assembly_observation")
    if not observation or observation["reset"] != reset:
        return None
    fixture, owner = targets(op["command"])[0]
    if (fixture, owner) != (observation["fixture"], observation["owner"]):
        raise ValueError("Wrong motion owner")
    if observation.get("surface") and observation["surface"]["crossing_frames"]:
        return "Measured lid and housing intersection"
    # An observation of a different part is never proof about this one.
    # An independent correct trace must still be allowed.
    return None


def motion_identity(command, native):
    """Reject pot-for-reservoir substitutions even without the old repair flag."""
    expected, observed = targets(command), targets(native)
    if len(expected) != 1 or len(observed) != 1:
        return False
    (name, owner), (part, selected) = expected[0], observed[0]
    return (
        command.split("]")[0] == native.split("]")[0]
        and owner == selected
        and name.replace("_", "") == part.replace("_", "")
    )
