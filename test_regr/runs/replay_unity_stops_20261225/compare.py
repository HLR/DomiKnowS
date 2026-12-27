"""Compare full Unity execution, calibrated trials and EAI safety decisions separately."""

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "replay_eai_controller_20261225"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(path, key):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    result = {key(r): r for r in rows}
    assert len(result) == len(rows)
    return result


def verify_extraction(events, commands):
    """A positive sensor observation must precede the matching successful grab."""
    extracted = set()
    seen = set()
    for i, event in enumerate(events):
        fields = event.split("\t")
        if fields[0] == "shelf-visible":
            origin, hit = [tuple(map(float, s.strip("()").split(","))) for s in fields[1:3]]
            assert len(origin) == len(hit) == 3 and 0 < math.dist(origin, hit) <= 1.30101
            tag, step, obj, clear = events[i + 1].split("\t")
            assert tag == "live-sight" and clear == "True"
            assert commands[int(step)].endswith(f"({obj})")
            seen.add((step, obj))
        if fields[0] == "shelf-extracted":
            _, step, obj = fields
            assert commands[int(step)].startswith("[GRAB]") and (step, obj) in seen
            assert any(row.startswith(f"resume\t{step}\t") for row in events[i + 1 :])
            extracted.add(obj)
    assert extracted


def compare_unity():
    selected = {r["plan"] for r in csv.DictReader((BASE / "remaining.csv").read_text().splitlines())}
    old, new = [index(d / "results.jsonl", lambda r: r["key"]) for d in (BASE, HERE)]
    observations = read(HERE / "observations.json")
    scripts = read(BASE / "scripts13.json")
    assert len(old) == 207 and old.keys() == new.keys() == scripts.keys()
    failed = {k for k in selected if old[k]["status"] == "unsuccessful"}
    assert len(selected) == 65 and len(failed) == 41 and failed == observations.keys()
    assert all(new[k] == old[k] for k in old.keys() - failed)
    vocab = [
        line.split("\t")[2].split()
        for line in (HERE / "verbs.tsv").read_text(encoding="utf-8-sig").splitlines()
    ]
    assert len(vocab) == 2
    table = []
    for k in sorted(failed):
        row = new[k]
        message = row.get("message") or ""
        trace = observations[k]
        commands = trace["binding"]["native_commands"]
        resume = {int(s.split("\t")[1]) for s in trace["after"] if s.startswith("resume\t")}
        match = re.search("Requested value '([A-Z]+)'", message)
        verb = ""
        if row["status"] == "completed":
            # Legacy combines the opening room and object WALK in one path.
            assert commands == [re.sub(r"\(\d+\.(\d+)\)", r"(\1)", s) for s in scripts[k]]
            assert commands[0] == "[WALK] <dining_room> (201)" and commands[1].startswith("[WALK]")
            assert not message and resume == set(range(1, len(commands)))
            assert len(commands) == len(scripts[k]) and not trace["binding"]["insertions"]
            verify_extraction(trace["after"], commands)
            cause = "completed"
        elif match:
            cause = "unsupported verb"
            verb = match[1]
            assert all(verb not in v for v in vocab)
            assert any(c.startswith("[" + verb + "]") for c in commands)
        elif "visibility" in message:
            cause = "occluded target"
        elif "select object" in message:
            cause = "target selection"
        else:
            assert "impossible to execute" in message
            cause = "native planner"
        table.append(
            {
                "plan": k,
                "before": old[k]["message"].strip().replace("\n", " "),
                "after": cause,
                "verb": verb,
                "commands": len(commands),
                "resumed_indices": len(resume),
                "last_resume": max(resume, default=None),
                "previous_prefix": old[k].get("prefix_attempt", {}).get("status"),
                "prefix": row.get("prefix_attempt", {}).get("status"),
                "last_prefix_resume": max(
                    (int(s.split("\t")[1]) for s in trace["after_prefix"] if s.startswith("resume\t")),
                    default=None,
                ),
                "handoff": row.get("handoff", {}).get("status"),
                "message": message.strip().replace("\n", " "),
            }
        )
    with (HERE / "stops.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    return {
        "before": Counter(r["status"] for r in old.values()),
        "after": Counter(r["status"] for r in new.values()),
        "recovered": [r["plan"] for r in table if r["after"] == "completed"],
        "breakdown": Counter(r["after"] for r in table),
        "unsupported": Counter(r["verb"] for r in table if r["verb"]),
        "prefix_gains": [
            r["plan"] for r in table if r["prefix"] == "completed" and r["previous_prefix"] != "completed"
        ],
    }


def compare_trials():
    a, b = [
        index(d / "trial-results.jsonl", lambda r: (r["plan"], r["index"], r["rule"])) for d in (BASE, HERE)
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
        a = replay(BASE / f"complete-{mode}.jsonl", mode)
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
                {"before": u, "after": v, "rows": count} for (u, v), count in versions.items()
            ],
            "changes": changes,
            "lost_passes": [
                k for k in a if a[k]["safety_status"] == "passed" and b[k]["safety_status"] != "passed"
            ],
            "new_violations": [k for k in a if not a[k]["violations"] and b[k]["violations"]],
            "admission_changes": [k for k in a if a[k]["selected"] != b[k]["selected"]],
            "recovered_scripts": {
                k: [b[k]["safety_status"], b[k]["missing"]] for k in report["unity"]["recovered"]
            },
        }
    report["mode_differences"] = [k for k in outputs[0] if outputs[0][k] != outputs[1][k]]
    (HERE / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["unity"], report["trials"], report["joint"]["after"], len(report["joint"]["changes"]))


if __name__ == "__main__":
    main()
