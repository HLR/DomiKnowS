"""Promote a completed replay only after matching complete reference and operation outputs."""
import hashlib
import json
from pathlib import Path
import shutil

d=Path(__file__).parent
stage=d/"verified"
prev=d/"incremental"

def records(path,name):
    rows=[json.loads(line) for line in path.open()]
    out={r[name]:r for r in rows}
    assert len(out)==len(rows)
    return out

def profile(folder):
    return json.load(open(folder/"final/calibrated-reconstruction.json"))

for mode in ("standalone","joint"):
    path="final-"+mode+".jsonl"
    a,b=[records(folder/path,"task_id") for folder in (d,stage)]
    assert len(a)==438 and a.keys()==b.keys()
    for folder,rows in ((d,a),(stage,b)):
        sha=profile(folder)["sha256"]
        digests=[r.pop("reconstruction_sha256") for r in rows.values() if "reconstruction_sha256" in r]
        assert len(digests)==207 and set(digests)=={sha}
    assert a==b, [k for k in a if a[k]!=b[k]]
    def decisions(folder):
        rows=records(folder/"finalops"/(mode+".jsonl"),"plan")
        assert len(rows)==207
        return {(plan,c["operation"],c["rule"],c["status"]) for plan,row in rows.items() for c in row["checks"]}
    assert len(decisions(d))==457 and decisions(d)==decisions(stage)
    print(mode,"438 reference outcomes and 457 operation decisions matched")
a,b=[profile(folder)["profile"]["scenes"] for folder in (d,stage)]
assert a.keys()==b.keys() and all(a[k].get("calibrated_trials")==b[k].get("calibrated_trials") for k in a)
print("Identical trials",sum(len(s.get("calibrated_trials",{})) for s in a.values()))
prev.mkdir()
for name in ["final","finalops","finalops.sh","finalops.sh.log","finalops.sh.err","operation.tgz","getfinal.py","getfinal.log","getfinal.err"]+["final-"+mode+"."+suffix for mode in ("standalone","joint") for suffix in ("jsonl","log","err")]:
    p=stage/name
    assert p.exists()
    (d/name).rename(prev/name)
    if p.is_dir():shutil.copytree(p,d/name)
    else:shutil.copy2(p,d/name)
print("Final profile",profile(d)["sha256"])
