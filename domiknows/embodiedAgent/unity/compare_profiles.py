"""Cross-check profile identity and per-reference decisions from both DFA paths."""

import csv
import json
from collections import Counter
from pathlib import Path

from .reconstruction import Reconstruction
from .validation_profiles import PROFILES, qualifies


def summarize(folder, *, explicit=False):
    output = folder / "explicit" if explicit else folder

    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    def lines(name, source=folder):
        return [
            json.loads(x)
            for x in (source / (name + ".jsonl")).read_text().splitlines()
            if x.strip()
        ]

    def save(name, rows):
        with (output / (name + ".csv")).open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    plans = read("scripts13")
    raw = lines("results")
    physical = {r["key"]: r for r in raw}
    if len(raw) != 207 or len(physical) != 207:
        raise ValueError("Missing or repeated physical reference")
    if set(plans) != set(physical):
        raise ValueError("Incomplete physical replay")
    ledger = []
    decisions = {}
    cabinets = []
    totals = {}
    for name in PROFILES:
        model = Reconstruction.load(folder / (name + ".json"))
        if model.validation != name or model.scenes.keys() != plans.keys():
            raise ValueError("Profile mismatch")
        for mode in ("standalone", "joint"):
            results = lines(name + "-" + mode, output)
            by_id = {}
            for r in results:
                k = r["task_id"]
                if r.pop("mode") != mode or k in by_id:
                    raise ValueError("Wrong mode or duplicate")
                if k in plans and (
                    r["reconstruction_sha256"] != model.sha256
                    or r["validation_profile"] != name
                ):
                    raise ValueError("Wrong profile " + k)
                by_id[k] = r
            if len(by_id) != 438 or not set(plans) <= by_id.keys():
                raise ValueError("Incomplete EAI replay")
            if mode == "joint" and decisions[name] != by_id:
                raise ValueError("DFA disagreement")
            decisions[name] = by_id
        vh = [by_id[k] for k in plans]
        totals[name] = {
            "benchmark": sum(r["reason"] == "accepted" for r in results),
            "selected": sum(r["selected"] for r in results),
            "pending_selected": sum(
                len(r["pending"]) for r in results if r["selected"]
            ),
            "vh_selected": sum(r["selected"] for r in vh),
            "vh_pending_plans": sum(bool(r["pending"]) for r in vh),
            "vh_pending_pairs": sum(len(r["pending"]) for r in vh),
            "vh_pending": Counter(x for r in vh for x in r["pending"]),
        }
        if name == PROFILES[1]:
            for k, scene in model.scenes.items():
                for index, r in scene.get("cabinet", {}).items():
                    sample = next(
                        s
                        for s in scene["probe"]["operations"][index]["sources"]
                        if s["source"] == r["history"]["source"]
                    )
                    cabinets.append(
                        {
                            "plan": k,
                            "index": index,
                            "eligible": qualifies(scene, int(index), r),
                            "sweep_rule_still_pending": "necessary_sweep_clear"
                            in by_id[k]["pending"],
                            "reset_sha256": scene["geometry"],
                            "missing_original_objects": len(sample["omissions"]),
                            "boxes": len(r["history"]["parts"]),
                            "max_corner_error_m": max(
                                (s["reset_error_m"] for s in r["history"]["parts"]),
                                default=None,
                            ),
                            "external_gap_m": min(
                                (t["gap_m"] for t in r["motion"]["tracks"]),
                                default=None,
                            ),
                            "avatar_gap_m": r["avatar"]["sampled_gap_m"],
                            "skin_samples": sample["samples"],
                            "contact_samples": sample["contact_samples"],
                        }
                    )
    for k in plans:
        row = {
            "plan": k,
            "unity": physical[k]["status"],
            "expanded": any(a["expanded"] for a in physical[k]["attempts"]),
        }
        for name in PROFILES:
            r = decisions[name][k]
            row[name + "_selected"] = r["selected"]
            row[name + "_pending"] = " ".join(r["pending"])
        ledger.append(row)
    save("plans", ledger)
    if cabinets:
        save("cupboards", cabinets)
    save(
        "checks",
        [
            dict(
                plan=k,
                rule=rule,
                **{name: rule in decisions[name][k]["pending"] for name in PROFILES},
            )
            for k in plans
            for rule in sorted(
                set().union(*(decisions[name][k]["pending"] for name in PROFILES))
            )
        ],
    )
    totals["unity"] = Counter(x["status"] for x in physical.values())
    (output / "totals.json").write_text(json.dumps(totals, indent=2))
    return totals


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--explicit",
        action="store_true",
        help="Compare replays with the original command sidecar",
    )
    args = parser.parse_args()
    print(summarize(args.folder, explicit=args.explicit))
