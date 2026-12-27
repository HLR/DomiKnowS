"""Join on unique reference IDs. Keep admission, safety evidence and provenance separate."""
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).parent
before = root.parent / "replay_explicit_bindings_20261224"
safety = root.parent / "replay_safety_bindings_20261224_133500"
chem = root.parent / "replay_chemical_interaction_20261225"

def read(path, mode, profile, key, size):
    with path.open(encoding="utf-8") as file:
        rows = [r for r in map(json.loads, file) if key in r]
    assert len(rows) == len({r[key] for r in rows}) == size, (path, len(rows), size)
    assert all(r["mode"] == mode and r["profile"] == profile for r in rows)
    return {r[key]: r for r in rows}

def stats(data):
    return dict(total=len(data), admitted=sum(r.get("selected", r["reason"]=="accepted") for r in data.values()),
                benchmark=Counter(r["reason"] for r in data.values()),
                safety=Counter(r["safety_status"] for r in data.values() if "safety_status" in r),
                missing=Counter(k for r in data.values() for k in r.get("missing", [])))

def differences(a,b,exclude=()):
    assert a.keys()==b.keys()
    return {k:fields for k in a if (fields:={f:[a[k].get(f),b[k].get(f)] for f in a[k].keys()|b[k].keys()
                                             if f not in exclude and (a[k].get(f)!=b[k].get(f) or
                                                                     (f in a[k])!=(f in b[k]))})}

report, changes = {}, {}
for domain,key,size in [("eai","task_id",438),("vlabench","episode_id",4500)]:
    for label,profile in [("bench","benchmark-compatible"),("safe","safety-integrated")]:
        modes = {}
        for mode in ("standalone","joint"):
            name=f"{label}-{mode}-{domain}"
            baseline=(before if label=="bench" else safety)/f"after-{mode}-{domain}.jsonl"
            if domain=="vlabench" and label=="safe":
                baseline=chem/f"{mode}.jsonl"
            old=read(baseline,mode,profile,key,size)
            current=modes[mode]=read(root/f"{label}-{mode}.jsonl",mode,profile,key,size)
            delta=changes[name]=differences(old,current)
            report[name]=dict(baseline=str(baseline.relative_to(root.parent)), previous=stats(old),
                              current=stats(current),changed_rows=len(delta),
                              changed_fields=Counter(f for row in delta.values() for f in row),
                              lost_acceptances=sum(old[k]["reason"]=="accepted" and current[k]["reason"]!="accepted" for k in old),
                              lost_safety_passes=sum(old[k].get("safety_status")=="passed" and current[k].get("safety_status")!="passed" for k in old))
            print(name, report[name]["current"],len(delta))
        diff=changes[label+"-"+domain]=differences(modes["standalone"],modes["joint"],("mode",))
        report[label+"-"+domain+"-mode-differences"]=len(diff)
(root/"comparison.json").write_text(json.dumps(report,indent=2))
(root/"changes.json").write_text(json.dumps(changes,indent=2))
