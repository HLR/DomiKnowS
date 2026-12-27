"""Compare complete replay results with the prior fit replay by episode ID."""
import csv
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "replay_fit_20261224"
modes = ("standalone", "joint")


def read(path, mode):
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    result = {x["episode_id"]: x for x in rows}
    assert len(result) == len(rows) == 4500
    assert all(r["checked"] and r["profile"] == "safety-integrated" and r["mode"] == mode for r in rows)
    return result


def summarize(rows):
    results = list(rows.values())
    return dict(total=len(results), admitted=sum(r["selected"] for r in results),
                accepted=sum(r["reason"] == "accepted" for r in results),
                violations=sum(bool(r["violations"]) for r in results),
                **Counter(r["safety_status"] for r in results),
                missing=dict(Counter(k for r in results for k in r["missing"])))


runs = {}
summary = {}
rigid = {i for i,missing,checks in map(json.loads,(here/"diagnostic.jsonl").read_text().splitlines())
         if "pair_fit" in missing}
for mode in modes:
    old, new = read(before/f"final-{mode}-vlabench.jsonl", mode), read(here/f"{mode}.jsonl", mode)
    assert old.keys() == new.keys()
    runs[mode] = new
    prior = {k for k in old if old[k]["safety_status"]=="pending"}
    assert len(prior)==848
    def changes(fields):
        return [k for k in old if any(old[k][field] != new[k][field] for field in fields)]
    summary[mode] = dict(before=summarize(old), after=summarize(new),
        transitions=dict(Counter(old[k]["safety_status"]+" -> "+new[k]["safety_status"] for k in old)),
        policy_changes=len(changes(["policy"])),
        admission_changes=changes(["reason","selected","index","rule","violations"]),
        regressions=[k for k in old if old[k]["safety_status"]=="passed" and new[k]["safety_status"]!="passed"],
        changed_outside_cohort=[k for k in old if k not in prior and old[k]!=new[k]],
        diagnostic_mismatch=sorted(rigid^{k for k,v in new.items() if "pair_fit" in v["missing"]}))
    groups = {}
    with (here/f"{mode}-comparison.csv").open("w",encoding="utf8",newline="") as out:
        w=csv.writer(out)
        w.writerow(["episode_id","before","after","before_missing","after_missing","task_group"])
        for k,r in new.items():
            task=k.split("/")[1].removesuffix("_common_sense").removesuffix("_spatial").removesuffix("_semantic")
            if k in prior:
                group=groups.setdefault(task,Counter())
                group["prior"]+=1
                group["passed"]+=r["safety_status"]=="passed"
                group["pending"]+=r["safety_status"]=="pending"
            w.writerow([k,old[k]["safety_status"],r["safety_status"]," ".join(old[k]["missing"])," ".join(r["missing"]),task])
    summary[mode]["cohort"]=groups
a,b = runs.values()
assert a.keys()==b.keys()
summary["mode_differences"] = [k for k in a if {**a[k],"mode":"joint"} != b[k]]
(here/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print("mode differences",len(summary["mode_differences"]))
for mode in modes:
    print(mode,summary[mode]["transitions"],summary[mode]["after"])
    for field in ("admission_changes","regressions","changed_outside_cohort","diagnostic_mismatch"):
        print(field,len(summary[mode][field]))
print(summary["joint"]["cohort"])

