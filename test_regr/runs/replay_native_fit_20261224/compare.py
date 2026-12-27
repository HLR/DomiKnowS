"""Join the native refinement replays to the original 633-pending baseline."""
from pathlib import Path
import json
import csv
from collections import Counter

here = Path(__file__).parent
before = here.parent/"replay_pending_20261224"
placement = {r["episode_id"]:r for r in csv.DictReader((before/"placement-review.csv").open())}
settled = {r["episode"]:r for r in map(json.loads,(here/"settle.log").read_text().splitlines())}
diag = {i:bool(m) for i,m,c in map(json.loads,(here/"diagnostic.jsonl").read_text().splitlines())}
assert placement.keys()==diag.keys() and len(placement)==33


def load(folder,mode):
    rows = list(map(json.loads,(folder/(mode+".jsonl")).read_text(encoding="utf8").splitlines()))
    data = {x["episode_id"]:x for x in rows}
    assert len(rows)==len(data)==4500
    assert all(x["mode"]==mode and x["checked"] and x["profile"]=="safety-integrated" for x in rows)
    return data


def counts(data):
    return dict(total=len(data), admitted=sum(x["selected"] for x in data.values()),
                violations=sum(bool(x["violations"]) for x in data.values()),
                missing=Counter(k for x in data.values() for k in x["missing"]),
                **Counter(x["safety_status"] for x in data.values()))


report, runs = {}, []
for mode in ("standalone", "joint"):
    old, new = load(before,mode), load(here,mode)
    runs.append(new)
    assert old.keys()==new.keys()
    assert {i for i in old if "pair_fit" in old[i]["missing"]}==placement.keys()
    transitions = Counter(old[i]["safety_status"]+" -> "+new[i]["safety_status"] for i in old)
    changes = {k:sum(old[i][k]!=new[i][k] for i in old) for k in ("reason","index","rule","selected","policy","violations")}
    report[mode] = dict(before=counts(old),after=counts(new),transitions=transitions,changes=changes,
                       regressions=[i for i in old if old[i]["safety_status"]=="passed" and new[i]["safety_status"]!="passed"],
                       changed_outside_placement=[i for i in old if i not in placement and old[i]!=new[i]],
                       diagnostic_mismatch=[i for i in diag if diag[i]!=("pair_fit" in new[i]["missing"])])
    with (here/(mode+"-comparison.csv")).open("w",encoding="utf8",newline="") as out:
        w=csv.writer(out)
        w.writerow(["episode_id","before","after","before_missing","after_missing","admitted"])
        for i,x in new.items():
            w.writerow([i,old[i]["safety_status"],x["safety_status"]," ".join(old[i]["missing"])," ".join(x["missing"]),x["selected"]])
report["mode_differences"] = [i for i in runs[0] if dict(runs[0][i],mode="joint")!=runs[1][i]]
with (here/"placement-review.csv").open("w",encoding="utf8",newline="") as out:
    w=csv.writer(out)
    w.writerow(["episode_id","operation","source","receiver","reset_tilt_degrees","original_finding",
                "standalone","joint","diagnostic_only_tilt_after_1s","diagnostic_only_displacement_m"])
    for i,r in placement.items():
        w.writerow([i,r["operation"],r["source"],r["receiver"],r["receiver_tilt_deg"],r["finding"],
                    *(data[i]["safety_status"] for data in runs),settled.get(i,{}).get("after_deg"),settled.get(i,{}).get("travel_m")])
print(json.dumps(report,indent=2))
(here/"summary.json").write_text(json.dumps(report,indent=2)+"\n")

