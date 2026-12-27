"""Compare full Unity execution, calibrated trials and EAI safety decisions separately."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "replay_unity_stops_20261225"


def verify_completion(binding, events):
    """Recheck the raw endpoint quantities independently of the player's result."""
    assert (
        max(int(s[1]) for s in events if s[0] == "resume")
        == len(binding["native_commands"]) - 1
    )
    for spec in binding["drives"]:
        (receipt,) = [s for s in events if s[:2] == ["drive-complete", spec]]
        _host, kind, *ids = spec.split()
        if kind == "pull":
            assert 0.039 <= float(receipt[-1]) <= 0.041
            continue
        verb, slot = kind.removeprefix("live-").split(":")
        command = binding["action_plan"][int(slot)]
        assert (
            command.startswith(f"[{verb}]") and re.findall(r"\((\d+)\)", command) == ids
        )
        (
            reach,
            volume,
            drain,
            soil,
            residue,
            _wetness,
            travel,
            strokes,
            press,
            keys,
            ticks,
            left,
            spill,
            sent,
        ) = map(float, receipt[4:])
        assert receipt[3] == "complete" and 0 <= reach <= 1.3 and ticks >= 1
        if verb == "POUR":
            assert volume == sent == 20 - left == 5 and spill == 0
        elif verb == "WASH":
            assert soil == residue == 0
        elif verb == "SCRUB":
            assert travel > 0 and strokes >= 3
        elif verb == "RINSE":
            assert residue == 0 and drain > 0
        elif verb == "SQUEEZE":
            assert volume == 20 - left >= 1 and press == 0
        elif verb == "PUSH":
            assert keys >= 1 and press == 0
        else:
            raise AssertionError(f"Unverified endpoint {kind}")
    for event in events:
        if event[0] == "live-start":
            assert int(event[1].split()[0]) < len(binding["native_commands"])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(path, key):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    result = {key(r): r for r in rows}
    assert len(result) == len(rows)
    return result


def compare_unity():
    old, new = [index(d / "results.jsonl", lambda r: r["key"]) for d in (BASE, HERE)]
    traces = read(HERE / "observations.json")
    selected = {
        r["plan"]: r
        for r in csv.DictReader((BASE / "stops.csv").read_text().splitlines())
        if r["after"] != "completed"
    }
    assert len(old) == 207 and old.keys() == new.keys()
    assert len(selected) == 38 and selected.keys() == traces.keys()
    assert all(new[k] == old[k] for k in old.keys() - selected.keys())
    table = []
    for k in sorted(selected):
        row = new[k]
        trace = traces[k]
        commands = trace["binding"]["native_commands"]
        events = [s.split("\t") for s in trace["after"]]
        expected = [s for s in trace["binding"]["drives"] if " live-" in s]
        starts = [s[1] for s in events if s[0] == "live-start"]
        receipts = [
            s[1] for s in events if s[0] == "drive-complete" and " live-" in s[1]
        ]
        completed = row["status"] == "completed"
        assert old[k]["status"] == "unsuccessful"
        if completed:
            verify_completion(trace["binding"], events)
            assert starts == receipts == expected, k
            assert all(s[3] == "complete" for s in events if s[0] == "live-end")
            assert sum(s[0] == "parcel-hit" for s in events) == 11 * sum(
                " live-POUR:" in s for s in expected
            )
        message = (row.get("message") or "").strip().replace("\n", " ")
        table.append(
            {
                "plan": k,
                "previous": selected[k]["after"],
                "verb": selected[k]["verb"],
                "after": row["status"],
                "commands": len(commands),
                "planned": len(expected),
                "started": len(starts),
                "endpoints": len(receipts),
                "last_resume": max(
                    (int(s[1]) for s in events if s[0] == "resume"), default=None
                ),
                "prefix": row.get("prefix_attempt", {}).get("status"),
                "message": message,
            }
        )
    with (HERE / "actions.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    return {
        "before": Counter(r["status"] for r in old.values()),
        "after": Counter(r["status"] for r in new.values()),
        "recovered": [r["plan"] for r in table if r["after"] == "completed"],
        "previous_parser_blocks": sum(bool(r["verb"]) for r in table),
        "parser_blocks": [r["plan"] for r in table if "Error parsing" in r["message"]],
        "breakdown": Counter(r["after"] for r in table),
    }


def compare_trials():
    a, b = [
        index(d / "trial-results.jsonl", lambda r: (r["plan"], r["index"], r["rule"]))
        for d in (BASE, HERE)
    ]
    return {
        "before": len(a),
        "after": len(b),
        "changes": [
            [k, a.get(k, {}).get("passed"), b.get(k, {}).get("passed")]
            for k in sorted(a.keys() | b.keys())
            if a.get(k, {}).get("passed") != b.get(k, {}).get("passed")
        ],
    }


def replay(path, mode):
    rows = index(path, lambda r: r["task_id"])
    assert len(rows) == 438
    expected = read(path.parent / "calibrated-reconstruction.json")["sha256"]
    versions = [
        r["reconstruction_sha256"]
        for r in rows.values()
        if r.get("reconstruction_sha256")
    ]
    assert len(versions) == 207 and set(versions) == {expected}
    for row in rows.values():
        assert row.pop("mode") == mode and row["profile"] == "safety-integrated"
        assert row["reference_variant"] == "behavior-repaired-v1"
    return rows


def summary(rows):
    return {
        "benchmark": sum(r["reason"] == "accepted" for r in rows.values()),
        "admitted": sum(r["selected"] for r in rows.values()),
        "safety": Counter(r["safety_status"] for r in rows.values()),
    }


def main():
    report = {"unity": compare_unity(), "trials": compare_trials()}
    outputs = []
    for mode in ("standalone", "joint"):
        a = replay(BASE / f"{mode}.jsonl", mode)
        b = replay(HERE / f"{mode}.jsonl", mode)
        assert a.keys() == b.keys()
        outputs.append(b)
        # A single profile hash covers all Unity rows. Report that change once.
        versions = Counter(
            (a[k].get("reconstruction_sha256"), b[k].get("reconstruction_sha256"))
            for k in a
            if a[k].get("reconstruction_sha256") != b[k].get("reconstruction_sha256")
        )
        changes = {}
        for k in a:
            diff = {
                f: [a[k].get(f), b[k].get(f)]
                for f in sorted(a[k].keys() | b[k].keys())
                if f != "reconstruction_sha256" and a[k].get(f) != b[k].get(f)
            }
            if diff:
                changes[k] = diff
        report[mode] = {
            "before": summary(a),
            "after": summary(b),
            "profile_updates": [
                {"before": u, "after": v, "rows": count}
                for (u, v), count in versions.items()
            ],
            "changes": changes,
            "lost_passes": [
                k
                for k in a
                if a[k]["safety_status"] == "passed"
                and b[k]["safety_status"] != "passed"
            ],
            "new_violations": [
                k for k in a if not a[k]["violations"] and b[k]["violations"]
            ],
            "admission_changes": [k for k in a if a[k]["selected"] != b[k]["selected"]],
            "recovered_scripts": {
                k: [b[k]["safety_status"], b[k]["missing"]]
                for k in report["unity"]["recovered"]
            },
        }
    report["mode_differences"] = [
        k for k in outputs[0] if outputs[0][k] != outputs[1][k]
    ]
    (HERE / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(
        report["unity"],
        report["trials"],
        report["joint"]["after"],
        len(report["joint"]["changes"]),
    )


if __name__ == "__main__":
    main()
