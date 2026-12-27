"""Check the full records against each matching mode and against the other mode."""

import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).parent
sources = {
    "eai": ("replay_native_vh44_20261226", "final-", "task_id", 438),
    "vlabench": ("replay_native_vh44_20261226", "vlabench-", "episode_id", 4500),
}


def read(path, mode, key, count):
    index = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row.pop("mode") == mode and row["profile"] == "safety-integrated"
        if key == "task_id":
            assert row["reference_variant"] == "behavior-repaired-v1"
        assert row[key] not in index
        index[row[key]] = row
    assert len(index) == count, (path, len(index))
    return index


def summary(index):
    rows = list(index.values())
    return dict(
        references=len(rows),
        goals=sum(r["reason"] == "accepted" for r in rows),
        admitted=sum(r["selected"] for r in rows),
        status=Counter(r["safety_status"] for r in rows),
        pending=Counter(k for r in rows for k in r["pending"]),
        missing=Counter(k for r in rows for k in r["missing"]),
    )


def diff(a, b):
    assert a.keys() == b.keys()
    return {
        k: sorted(
            f
            for f in a[k].keys() | b[k].keys()
            if f not in a[k] or f not in b[k] or a[k][f] != b[k][f]
        )
        for k in a
        if a[k] != b[k]
    }


report = {}
pending = []
for domain, (folder, prefix, key, count) in sources.items():
    standalone = None
    for mode in ("standalone", "joint"):
        old = read(root.parent / folder / f"{prefix}{mode}.jsonl", mode, key, count)
        name = "validated" if domain == "eai" else domain
        new = read(root / f"{name}-{mode}.jsonl", mode, key, count)
        if domain == "eai":
            raw = read(root / f"eai-{mode}.jsonl", mode, key, count)
            for rows, folder_name in ((raw, "raw"), (new, "validated")):
                sha = json.loads(
                    (root / folder_name / "calibrated-reconstruction.json").read_text()
                )["sha256"]
                assert {
                    r["reconstruction_sha256"]
                    for r in rows.values()
                    if "reconstruction_sha256" in r
                } == {sha}
            extra = {
                k: fields
                for k, fields in diff(raw, new).items()
                if set(fields) - {"reconstruction_sha256"}
            }
            print("Additional recovery", extra)
            assert set(extra) == {"772_1", "26_1", "429_2"}
            report[f"vh45-{mode}-recovered"] = extra
            assert (
                raw["26_1"]["safety_status"] == "pending"
                and new["26_1"]["safety_status"] == "passed"
            )
            report[f"vh45-{mode}"] = summary(raw)
            if mode == "standalone":
                previous = raw
            else:
                assert raw == previous
        changes = diff(old, new)
        decisions = {
            k: [f for f in fields if f != "reconstruction_sha256"]
            for k, fields in changes.items()
            if set(fields) - {"reconstruction_sha256"}
        }
        print("Beyond archive digest", len(decisions), list(decisions)[:10])
        for k, r in new.items():
            assert (
                r["policy"] == old[k]["policy"] and r["selected"] == old[k]["selected"]
            )
            assert not r["violations"]
            assert r["reason"] == old[k]["reason"] == "accepted"
            assert r["safety_status"] == old[k]["safety_status"] or (
                old[k]["safety_status"],
                r["safety_status"],
            ) == ("pending", "passed")
        if domain == "vlabench":
            assert not changes
        transitions = {
            k: dict(
                before=old[k]["safety_status"],
                after=new[k]["safety_status"],
                cleared=sorted(set(old[k]["pending"]) - set(new[k]["pending"])),
                reopened=sorted(set(new[k]["pending"]) - set(old[k]["pending"])),
            )
            for k in decisions
        }
        print(transitions)
        report[f"{domain}-{mode}"] = dict(
            before=summary(old),
            after=summary(new),
            changes=changes,
            decision_changes=decisions,
            transitions=transitions,
        )
        print(domain, mode, summary(new)["status"], "changed", len(changes))
        if mode == "standalone":
            standalone = new
            for identifier, row in new.items():
                if row["safety_status"] == "pending":
                    simulator = (
                        "VLABench"
                        if domain == "vlabench"
                        else ("BEHAVIOR" if "igibson_sha256" in row else "VirtualHome")
                    )
                    pending.append(
                        [
                            simulator,
                            identifier,
                            *[
                                " | ".join(row[field])
                                for field in (
                                    "pending",
                                    "missing_observations",
                                    "missing_metadata",
                                )
                            ],
                        ]
                    )
        else:
            report[domain + "-mode-differences"] = diff(standalone, new)
            print("Mode differences", len(report[domain + "-mode-differences"]))
            assert standalone == new
with (root / "pending.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        ["benchmark", "reference", "rules", "missing_observations", "missing_metadata"]
    )
    writer.writerows(pending)
print(Counter(item[0] for item in pending))
(root / "comparison.json").write_text(json.dumps(report, indent=2))
