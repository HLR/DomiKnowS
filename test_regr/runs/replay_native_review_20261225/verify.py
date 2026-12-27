"""Cross-check native receipts against the baseline. Do not mix trial rows from different resets."""
import json, csv, sys
from pathlib import Path
from collections import Counter
root=Path(__file__).parent
before=root.parent/"replay_eai_clearance_20261225"
def archive(path):
    return json.loads(path.read_text())["profile"]
def records(path):
    return list(map(json.loads,path.read_text().splitlines()))
a=archive(before/"calibrated-reconstruction.json")
b=archive(root/sys.argv[1])
assert {k:v for k,v in a.items() if k!="scenes"}=={k:v for k,v in b.items() if k!="scenes"}
assert a["scenes"].keys()==b["scenes"].keys()
changes=[]
for key,old in a["scenes"].items():
    current=b["scenes"][key]
    if old==current:continue
    print(key,"changed fields",[k for k in current.keys()|old.keys() if old.get(k)!=current.get(k)])
    assert all(current[k]==old[k] for k in ["graph","scene","bindings","inventory_sha256"])
    prev=old.get("calibrated_trials",{})
    new=current.get("calibrated_trials",{})
    assert prev.keys()<=new.keys(),key
    for i,r in new.items():
        assert r["plan"]==key and r["index"]==int(i)
        if i in prev:
            assert all(prev[i][k]==r[k] for k in ("action","subject","destination","prefix","state_hash","rule","command"))
        else:changes.append((key,int(i),r["rule"],r["command"]))
print("New operation checks",len(changes))
remaining=list(csv.DictReader((before/"remaining.csv").open()))
prior={(r['plan'],int(r['index']),r['rule'],r['command']) for r in remaining}
assert set(changes)<=prior
with (root/"operation-gains.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["plan","index","rule","command"])
    w.writerows(sorted(changes))
slots={(r["plan"],r["index"]):r for r in records(root/"slot-trials.jsonl")}
with (root/"remaining.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=remaining[0].keys())
    w.writeheader()
    for r in remaining:
        if (r['plan'],int(r['index']),r['rule'],r['command']) in changes:
            continue
        trial=slots.get((r["plan"],int(r["index"])))
        if trial and trial["plan"]=="772_1":
            assert not trial["passed"] and r["command"]==trial["command"]
            r["finding"]=trial["measurement"].get("blocker",r["finding"])
        w.writerow(r)
ops=[r for r in records(root/"joints.jsonl") if r.get("motor")]
assert len(ops)==12 and all(r['prefix_ok'] for r in ops)
for idx in range(3):
    runs=[r["motor"][idx] for r in ops]
    candidates=[c for r in runs for c in r["result"]["candidates"]]
    print(runs[0]['tick'],Counter((c['status'],c['ticks']) for c in candidates),max(c['minimum_m'] for c in candidates),sum(r['changed'] for r in runs))
