"""Cross-check full safety replays by episode ID and account for every missing field."""
import csv
from collections import Counter
import json
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "replay_fit_20261224"
modes = ["standalone", "joint"]


def load(path, mode):
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    result = {x["episode_id"]: x for x in rows}
    assert len(rows) == len(result) == 4500
    assert all(x["mode"] == mode and x["profile"] == "safety-integrated" and x["checked"] for x in rows)
    return result


def summarize(rows):
    counts = Counter()
    missing = Counter()
    for x in rows.values():
        counts["admitted"] += int(x["selected"])
        counts["violations"] += bool(x["violations"])
        counts[x["safety_status"]] += 1
        missing.update(x["missing"])
    return dict(counts, missing=missing)


runs = {}
report = {}
for mode in modes:
    old = load(before / f"final-{mode}-vlabench.jsonl", mode)
    new = load(here / f"verified-{mode}.jsonl", mode)
    assert old.keys() == new.keys()
    runs[mode] = new
    prior = {i for i in old if old[i]["safety_status"] == "pending"}
    assert len(prior) == 848
    groups = {}
    report[mode] = dict(before=summarize(old), after=summarize(new),
        changed_admissions=[i for i in new if any(old[i][k]!=new[i][k] for k in ("reason","selected","index","rule"))],
        regressions=[i for i in new if i not in prior and new[i]["safety_status"]!="passed"],
        new_gaps=[i for i in new if set(new[i]["missing"])-set(old[i]["missing"])],
        cohort=groups)
    for i in sorted(prior):
        task = i.split("/")[1].removesuffix("_common_sense").removesuffix("_semantic").removesuffix("_spatial")
        counts = groups.setdefault(task, Counter())
        counts["before"] += 1
        counts[new[i]["safety_status"]] += 1
    print(mode, report[mode]["after"])
a, b = runs.values()
assert a.keys() == b.keys()
report["mode_differences"] = [i for i in a if dict(a[i],mode="joint") != b[i]]
for name, field in [("placement-review.csv","pair_fit"),("measurement-gaps.csv","receiver_has_room")]:
    with (here/name).open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {i for i,r in a.items() if field in r["missing"]}
    if field == "receiver_has_room":
        panels = {r["episode_id"] for r in rows if r["action"]=="press"}
        assert panels == {i for i,r in a.items() if "control_matches_fixture" in r["missing"]}
        rows = [r for r in rows if r["action"]=="pour"]
    assert expected == {r["episode_id"] for r in rows}
    print(name,len(expected),"verified episode IDs")
with (here/"verified-comparison.csv").open("w",encoding="utf8",newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["episode_id","baseline","standalone","joint","baseline_missing","standalone_missing","joint_missing"])
    for i in sorted(old):
        rows = [old[i], a[i], b[i]]
        writer.writerow([i]+[x["safety_status"] for x in rows]+[" ".join(x["missing"]) for x in rows])
(here/"verified-summary.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
print("Differences between modes",len(report["mode_differences"]))
print(report["joint"]["cohort"])
assert not report["mode_differences"]
for mode in modes:
    for k in ("changed_admissions","regressions","new_gaps"):
        assert not report[mode][k], (mode,k,report[mode][k][:5])

