"""Compare the two replays with the archived per-episode benchmark records."""
from collections import Counter
import json
from pathlib import Path

directory = Path(__file__).parent
baseline = directory.parent / "replay_document_bindings_20261225"
prior = directory.parent / "replay_generalized_vla_20261226"
inputs = json.loads((directory / "inputs.json").read_text(encoding="utf8"))
assert len(inputs) == 4500
assert inputs == json.loads((prior / "inputs.json").read_text(encoding="utf8"))


def load(path, mode):
    records = {}
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if "episode_id" not in row:
            assert "task_id" in row and path.parent == baseline
            continue
        key = row["episode_id"]
        assert row["mode"] == mode and row["profile"] == "benchmark-compatible"
        assert key not in records, key
        records[key] = row
    assert records.keys() == inputs.keys(), (path, len(records), len(records.keys() ^ inputs.keys()))
    return records


def changes(a, b, skip=()):
    return {k: delta for k in a if (delta := {
        f: [a[k].get(f), b[k].get(f)] for f in (a[k].keys() | b[k].keys()) - set(skip)
        if f not in a[k] or f not in b[k] or a[k][f] != b[k][f]})}


results = {}
summary = dict(episodes=len(inputs), tasks=dict(Counter(r["task"] for r in inputs.values())),
               input_blocks=dict(Counter(f for r in inputs.values() for f in r["fields"])))
diff = {}
summary["matching_prior_plan_hashes"] = len(inputs)
for mode in ("standalone", "joint"):
    old = load(baseline / f"bench-{mode}.jsonl", mode)
    new = results[mode] = load(directory / f"{mode}.jsonl", mode)
    diff[mode] = changes(old, new)
    diff["prior_" + mode] = changes(load(prior / f"{mode}.jsonl", mode), new)
    summary[mode] = dict(baseline=Counter(r["reason"] for r in old.values()),
                         current=Counter(r["reason"] for r in new.values()),
                         changed_records=len(diff[mode]),
                         changed_verdicts=sum(bool({"reason", "index"} & row.keys())
                                              for row in diff[mode].values()))
diff["cross_mode"] = changes(results["standalone"], results["joint"], ("mode",))
summary["cross_mode_differences"] = len(diff["cross_mode"])
for file, data in [("comparison", summary), ("differences", diff)]:
    (directory / f"{file}.json").write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf8")
print({k:v for k,v in summary.items() if k != "tasks"})
assert not any(diff.values())
assert all(summary[m]["current"] == {"accepted":4500} for m in results)
