"""Compare every mode by ID with the last committed 633-pending baseline."""
from pathlib import Path
import csv
import json
from collections import Counter

here = Path(__file__).parent
before = here.parent / "replay_pending_20261224"
latest = here.parent / "replay_native_fit_20261224"


def read(path, mode):
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    result = {x["episode_id"]: x for x in rows}
    assert len(result)==len(rows)==4500
    assert all(x["checked"] and x["profile"]=="safety-integrated" and x["mode"]==mode for x in rows)
    return result


def summarize(rows):
    counts = Counter(x["safety_status"] for x in rows.values())
    counts["violations"] = sum(bool(x["violations"]) for x in rows.values())
    counts["admitted"] = sum(x["selected"] for x in rows.values())
    return dict(counts, missing=Counter(k for x in rows.values() for k in x["missing"]))


runs = {}
report = {}
for mode in ("standalone", "joint"):
    old = read(before/f"verified-{mode}.jsonl", mode)
    new = read(latest/f"{mode}.jsonl", mode)
    initial = read(here/f"{mode}.jsonl", mode)
    combined = read(here/f"full-{mode}.jsonl", mode)
    assert old.keys()==new.keys()==initial.keys()==combined.keys()
    assert summarize(old)["pending"]==633
    runs[mode] = new
    prior = {k for k in old if old[k]["safety_status"]=="pending"}
    cohort = {}
    for key in prior:
        task = key.split("/")[1].removesuffix("_common_sense").removesuffix("_spatial").removesuffix("_semantic")
        cohort.setdefault(task, Counter())[new[key]["safety_status"]] += 1
    entry = dict(before=summarize(old), after=summarize(new), cohort=cohort,
                 first_search=summarize(initial), second_search=summarize(combined),
                 lost_passes=[k for k in old if k not in prior and new[k]["safety_status"]!="passed"],
                 changed_admission=[k for k in old if any(old[k][f]!=new[k][f]
                     for f in ("selected","reason","rule","index","violations"))],
                 newly_missing=[k for k in old if set(new[k]["missing"])-set(old[k]["missing"])],
                 changed_policy=sum(old[k]["policy"]!=new[k]["policy"] for k in old))
    report[mode] = entry
    print(mode, entry)
    with (here/f"{mode}-audit.csv").open("w", newline="", encoding="utf8") as fp:
        w=csv.writer(fp)
        w.writerow(["episode_id","baseline","first_search","second_search","final","missing_before","missing_after"])
        for k in sorted(old):
            w.writerow([k]+[x[k]["safety_status"] for x in (old,initial,combined,new)]
                       +[" ".join(x[k]["missing"]) for x in (old,new)])
a,b = runs.values()
report["mode_differences"] = [k for k in a if dict(a[k],mode="joint") != b[k]]
(here/"comparison.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
print("Differences between modes",len(report["mode_differences"]))
assert not report["mode_differences"]
for mode in runs:
    assert not any(report[mode][k] for k in ("lost_passes","changed_admission","newly_missing"))

