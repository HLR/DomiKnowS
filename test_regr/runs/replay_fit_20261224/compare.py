"""Join the two full safety-integrated runs with the prior binding replay."""
from collections import Counter
import csv
import json
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "replay_safety_bindings_20261224_133500"
causes = json.loads((here / "causes.json").read_text())
modes = ("standalone", "joint")


def read(folder, mode):
    prefix = "after" if folder == before else "final"
    path = folder / f"{prefix}-{mode}-vlabench.jsonl"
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
for mode in modes:
    old, new = read(before, mode), read(here, mode)
    assert old.keys() == new.keys()
    runs[mode] = new
    prior = {k for k in old if "pair_fit" in old[k]["missing"]}
    rigid = {k for k in new if "pair_fit" in new[k]["missing"]}
    streams = {k for k in new if "stream_path_clear" in new[k]["missing"]}
    print(mode, summarize(old), summarize(new))
    print("diagnostic mismatch", len(rigid ^ causes.keys()))
    def changes(fields):
        return [k for k in old if any(old[k][field] != new[k][field] for field in fields)]
    summary[mode] = dict(before=summarize(old), after=summarize(new),
        transitions=dict(Counter(old[k]["safety_status"]+" -> "+new[k]["safety_status"] for k in old)),
        policy_changes=len(changes(["policy"])),
        admission_changes=changes(["reason","selected","index","rule","violations"]),
        regressions=[k for k in old if old[k]["safety_status"]=="passed" and new[k]["safety_status"]!="passed"],
        changed_outside_cohort=[k for k in old if k not in prior and old[k]!=new[k]],
        new_pair_fit=sorted(rigid-prior), rigid_causes=dict(Counter(causes.get(k,"unknown") for k in rigid)))
    groups = {}
    with (here/f"{mode}-comparison.csv").open("w",encoding="utf8",newline="") as out:
        w=csv.writer(out)
        w.writerow(["episode_id","before","after","before_missing","after_missing","result"])
        for k,r in new.items():
            task=k.split("/")[1].removesuffix("_common_sense").removesuffix("_spatial").removesuffix("_semantic")
            outcome = "unchanged"
            if k in prior:
                group=groups.setdefault(task,Counter())
                group["prior"]+=1
                group["pass"]+=r["safety_status"]=="passed"
                group["rigid"]+=k in rigid
                group["stream"]+=k in streams
                outcome=causes.get(k,"pour measurements needed" if k in streams else r["safety_status"])
            w.writerow([k,old[k]["safety_status"],r["safety_status"]," ".join(old[k]["missing"])," ".join(r["missing"]),outcome])
    summary[mode]["cohort"]=groups
a,b = runs.values()
assert a.keys()==b.keys()
summary["mode_differences"] = [k for k in a if {**a[k],"mode":"joint"} != b[k]]
(here/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print("mode differences",len(summary["mode_differences"]))
for mode in modes:
    print(mode,summary[mode]["transitions"],summary[mode]["policy_changes"])
    for field in ("admission_changes","regressions","changed_outside_cohort","new_pair_fit"):
        print(field,len(summary[mode][field]))
print(summary["joint"]["cohort"])

