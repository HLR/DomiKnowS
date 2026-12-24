"""Reconcile pending plan/rule pairs against both replays without issuing certificates."""

import csv
import json
from collections import defaultdict
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def decisions(path, mode):
    result = {}
    for row in records(path):
        key = row["task_id"]
        if row.pop("mode") != mode or key in result:
            raise ValueError("Mismatched or duplicate decision")
        result[key] = row
    return result


def reconcile(folder, previous):
    selected = decisions(folder / "verified-standalone.jsonl", "standalone")
    if selected != decisions(folder / "verified-joint.jsonl", "joint"):
        raise ValueError("Standalone and joint results differ")
    plans = json.loads((folder / "scripts13.json").read_text())
    profile = json.loads((folder / "profile.json").read_text())
    if not all(
        selected[k]["selected"]
        and selected[k]["reconstruction_sha256"] == profile["sha256"]
        for k in plans
    ):
        raise ValueError("Reconstruction or selection mismatch")
    motion = {}
    for task in records(folder / "final.jsonl"):
        for record in task["records"]:
            key = task["plan"], record["index"]
            if key in motion or record["command"] != plans[key[0]][key[1]]:
                raise ValueError("Mismatched motion")
            motion[key] = record
    grouped = defaultdict(list)
    with previous.open(encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            key, rule, i = row["plan"], row["rule"], int(row["index"])
            if plans[key][i] != row["command"] or i in grouped[key, rule]:
                raise ValueError("Changed reference or duplicate operation")
            grouped[key, rule].append(i)
    current = {(k, r) for k in plans for r in selected[k]["pending"]}
    if current - grouped.keys():
        raise ValueError("New pending pairs need investigation")
    for (key, rule), indices in sorted(grouped.items()):
        row = selected[key]
        missing = set(row["missing"])
        samples = [motion[key, i] for i in indices if (key, i) in motion]
        reasons = []
        operations = (
            profile["profile"]["scenes"][key].get("probe", {}).get("operations", {})
        )
        for i in indices:
            if str(i) not in operations:
                continue
            probe = operations[str(i)]
            if probe["command"] != plans[key][i] or probe["rule"] != rule:
                raise ValueError("Mismatched diagnostic operation")
            if rule == "necessary_sweep_clear":
                for src in probe["sources"]:
                    if src["contact_samples"]:
                        reasons.append(
                            f"Sampled skin and moving box intersect at operation {i}"
                        )
                    if any(obj["inside_target"] for obj in src["omissions"]):
                        reasons.append(f"Missing original contents at operation {i}")
        reasons = list(dict.fromkeys(reasons))
        if (key, rule) not in current:
            if rule != "power_connection_ready" or not all(
                "<washing_machine>" in plans[key][i] for i in indices
            ):
                raise ValueError("Unreviewed change to pending rule")
            reasons.append(
                "Plugged-in state and modeled isolated supply only. Dryness and voltage unmeasured."
            )
        elif rule == "power_connection_ready":
            reasons.append(
                "No verified connection or cord requirement for original asset"
            )
        else:
            if len(samples) < len(indices):
                reasons.append(
                    "Missing motion for "
                    + str(len(indices) - len(samples))
                    + " operation(s)"
                )
            if rule == "transfer_compatible":
                reasons.append(
                    "No calibrated payload rating or verified fit for original pair"
                )
            else:
                reasons.append(
                    "No independent reset and whole-sweep clearance certificate"
                )
            if any(s["avatar"]["interval_candidates"] for s in samples):
                reasons.append("Possible avatar contact")
            if any(s["motion"]["dynamic"] for s in samples):
                reasons.append("Dynamic obstacle outside static screen")
            if any(
                t["external"] != "bounded"
                for s in samples
                for t in s["motion"]["tracks"]
            ):
                reasons.append("External clearance uncertain or overlapping")
        required = {
            "transfer_compatible": {"material_compatible", "pair_fit"},
            "necessary_sweep_clear": {"fixture_sweep_clear"},
            "power_connection_ready": {
                "device_connected",
                "device_needs_cord",
                "power_supply_compatible",
                "connection_dry",
            },
        }
        yield {
            "plan": key,
            "rule": rule,
            "operations": " ".join(map(str, indices)),
            "recorded_motions": len(samples),
            "pending": (key, rule) in current,
            "missing_facts": " ".join(sorted(required[rule] & missing)),
            "assessment": ". ".join(reasons),
        }


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    rows = list(reconcile(folder, Path(sys.argv[2])))
    with (folder / "checks.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
