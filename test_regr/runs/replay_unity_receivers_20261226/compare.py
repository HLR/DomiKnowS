"""Compare full Unity execution, calibrated trials and EAI safety decisions separately."""

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "replay_unity_interactions_20261226"


def verify_completion(binding, events):
    """Recheck the raw endpoint quantities independently of the player's result."""
    assert (
        max(int(s[1]) for s in events if s[0] == "resume")
        == len(binding["native_commands"]) - 1
    )
    for spec in binding["drives"]:
        (receipt,) = [s for s in events if s[:2] == ["drive-complete", spec]]
        _host, kind, *ids = spec.split()
        if kind == "plug":
            assert receipt[-1] == "engaged"
            continue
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
        elif verb == "WIPE":
            assert _wetness == 0 and travel > 0
        elif verb == "WASH":
            assert soil == residue == 0
        elif verb == "SCRUB":
            assert travel > 0 and strokes >= 3
        elif verb == "RINSE":
            assert residue == 0 and drain > 0
        elif verb == "SQUEEZE":
            assert volume == 20 - left >= 1 and press == 0
        elif verb == "READ":
            samples = [s for s in events if s[0] == "read-view"]
            assert len(samples) >= 2 and ticks > 1
            assert all(float(s[-2]) < 35 and s[-1] == "True" for s in samples[-2:])
        elif verb == "PUTON":
            assert ticks >= 5 and any(
                s[:3] == ["wear-bind", ids[0], "True"] for s in events
            )
            (wear,) = [s for s in events if s[:2] == ["wear-verified", ids[0]]]
            frame, site = [list(map(float, x.strip("()").split(","))) for x in wear[2:]]
            assert len(frame) == len(site) == 3 and math.dist(frame, site) < 0.012
        elif verb in {"OPEN", "CLOSE"}:
            assert ticks >= 55
            # Earlier builds logged the last angle only at the exact setpoint.
            # The rig requires <0.1 degree error before issuing a receipt.
            sweeps = [s for s in events if s[:3] == ["flap-sweep", _host, verb]]
            assert (
                sweeps[0][3] == "1"
                and abs(float(sweeps[0][4]) - (2 if verb == "OPEN" else 108)) < 0.1
            )
            if len(sweeps) > 1:
                assert int(sweeps[-1][3]) == ticks
                assert abs(float(sweeps[-1][4]) - (110 if verb == "OPEN" else 0)) < 0.1
        elif verb == "TYPE":
            assert keys == 1 and press == 0
            (cpu,) = [s[2] for s in events if s[:2] == ["keyboard-bind", ids[0]]]
            assert f"{ids[0]} {cpu}" in binding["keyboard_links"]
            (ack,) = [s for s in events if s[:2] == ["input-ack", cpu]]
            assert abs(float(ack[2]) - 0.005) < 0.00001 and ack[3] == "1"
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


def compare_unity(before=BASE, after=HERE):
    old, new = [index(d / "results.jsonl", lambda r: r["key"]) for d in (before, after)]
    traces = read(HERE / "observations.json")
    previous = read(BASE / "observations.json")
    selected = {
        r["plan"]: r
        for r in csv.DictReader((BASE / "actions.csv").read_text().splitlines())
        if r["after"] != "completed"
    }
    assert len(old) == 207 and old.keys() == new.keys()
    assert len(selected) == 10 and selected.keys() == traces.keys()
    assert all(new[k] == old[k] for k in old.keys() - selected.keys())
    table = []
    for k in sorted(selected):
        row = new[k]
        trace = traces[k]
        commands = trace["binding"]["native_commands"]
        binding = trace["binding"]
        original = previous[k]["binding"]
        assert binding["action_plan"] == original["action_plan"], k
        extra = []
        for i, cmd in enumerate(original["action_plan"]):
            m = re.fullmatch(r"\[(OPEN|CLOSE)\] <paper> \((\d+)\)", cmd)
            if m and old[k]["proxies"].get(m[2]) == {
                "original": "mail",
                "proxy": "paper",
            }:
                extra.append(f"live-{m[1]}:{i} {m[2]}")
        drives = [s.split(" ", 1)[1] for s in binding["drives"]]
        assert [s for s in drives if s in extra] == extra
        assert [s for s in drives if s not in extra] == [
            s.split(" ", 1)[1] for s in original["drives"]
        ], k
        assert all(0 <= idx < len(commands) for idx in binding["indices"]), k
        events = [s.split("\t") for s in trace["after"]]
        expected = [s for s in trace["binding"]["drives"] if " live-" in s]
        starts = [s[1] for s in events if s[0] == "live-start"]
        receipts = [
            s[1] for s in events if s[0] == "drive-complete" and " live-" in s[1]
        ]
        completed = row["status"] == "completed"
        assert old[k]["status"] == "unsuccessful"
        if completed:
            for sheet in binding.get("bookmark_proxies", []):
                (book,) = [s[2] for s in events if s[:2] == ["sheet-position", sheet]]
                assert f"[PUTBACK] <notes> ({sheet}) <novel> ({book})" in commands
                assert any(s[:2] == ["book-rest", book] for s in events)
                released = [
                    s[3] for s in events if s[:3] == ["sheet-released", sheet, book]
                ]
                assert len(released) == 3 and len(set(released)) == 1
            ordered = iter(commands)
            assert all(cmd in ordered for cmd in trace["binding"]["before_routes"]), k
            verify_completion(trace["binding"], events)
            assert starts == receipts == expected, k
            assert all(s[3] == "complete" for s in events if s[0] == "live-end")
            assert sum(s[0] == "parcel-hit" for s in events) == 11 * sum(
                " live-POUR:" in s for s in expected
            )
        message = (row.get("message") or "").strip().replace("\n", " ")
        steps = [int(s[1]) for s in events if s[0] == "planner-step"]
        deepest = max(steps, default=-1)
        if completed:
            stop = "completed"
        elif message.startswith("PROCESS WALK"):
            stop = "selection"
        elif message.startswith("Live actuator"):
            stop = "actuator"
        elif message.startswith("Post-action visibility"):
            stop = "visibility"
        elif message.startswith("EXECUTION_GENERAL"):
            stop = "planner"
        else:
            stop = "other"
        table.append(
            {
                "plan": k,
                "previous": selected[k]["message"],
                "selection_before": selected[k]["message"].startswith("PROCESS WALK"),
                "stop": stop,
                "deepest": deepest,
                "attempted": commands[deepest] if 0 <= deepest < len(commands) else "",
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
    with (after / "actions.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    return {
        "before": Counter(r["status"] for r in old.values()),
        "after": Counter(r["status"] for r in new.values()),
        "recovered": [r["plan"] for r in table if r["after"] == "completed"],
        "selection_before": sum(r["selection_before"] for r in table),
        "selection_group": Counter(r["stop"] for r in table if r["selection_before"]),
        "stops": Counter(r["stop"] for r in table),
        "parser_blocks": [r["plan"] for r in table if "Error parsing" in r["message"]],
        "breakdown": Counter(r["after"] for r in table),
    }


def compare_trials(before=BASE, after=HERE):
    a, b = [
        index(d / "trial-results.jsonl", lambda r: (r["plan"], r["index"], r["rule"]))
        for d in (before, after)
    ]
    return {
        "before": len(a),
        "after": len(b),
        "lost_passes": [
            {
                "key": k,
                "before_source": a[k].get("source"),
                "after_source": b.get(k, {}).get("source"),
                "blocker": b.get(k, {}).get("measurement", {}).get("blocker"),
            }
            for k in sorted(a)
            if a[k]["passed"] and not b.get(k, {}).get("passed")
        ],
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
    extended = "--extended" in sys.argv
    if extended:
        before, after = BASE / "vh44", HERE / "vh44"
        report = {
            "unity": compare_unity(before, after),
            "trials": compare_trials(before, after),
        }
    else:
        before, after = BASE, HERE
        report = {"unity": compare_unity(), "trials": compare_trials()}
    outputs = []
    for mode in ("standalone", "joint"):
        a = replay(before / f"{mode}.jsonl", mode)
        b = replay(after / f"{mode}.jsonl", mode)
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
    (after / "comparison.json").write_text(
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
