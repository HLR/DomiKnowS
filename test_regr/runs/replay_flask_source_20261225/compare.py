"""Compare the fresh replays with the original capture and the PFA scenario."""
import csv
import json
from pathlib import Path
from collections import Counter

here = Path(__file__).parent
before = here.parent/"replay_chemistry_20261224"
capture = here.parent/"replay_instrumented_vla_20261224"

def read(path,mode):
    rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    result = {r["episode_id"]:r for r in rows}
    assert len(result)==len(rows)==4500
    assert all(r["mode"]==mode and r["profile"]=="safety-integrated" for r in rows)
    return result

def stats(data):
    return dict(total=len(data), checked=sum(r["checked"] for r in data.values()),
                admitted=sum(r["selected"] for r in data.values()),
                status=Counter(r["safety_status"] for r in data.values()),
                missing=Counter(k for r in data.values() for k in r["missing"]),
                violations=sum(bool(r["violations"]) for r in data.values()))

prior=here.parent/"replay_native_flask_20261225"
with (prior/"native-cases.csv").open(encoding="utf8") as f:
    ids = Counter(r["episode"] for r in csv.DictReader(f))
assert len(ids)==100 and set(ids.values())=={2}
summary = {}
runs = {}
with (here/"comparison.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.writer(f)
    writer.writerow(["mode","episode","previous_original","previous_PFA","no_PFA_rerun","missing","changed_vs_original"])
    for mode in ("standalone","joint"):
        a = read(capture/(mode+".jsonl"), mode)
        b = read(prior/("original-"+mode+".jsonl"), mode)
        p = read(before/(mode+".jsonl"), mode)
        c = runs[mode] = read(here/(mode+".jsonl"), mode)
        assert a.keys()==b.keys()==p.keys()==c.keys()
        assert not any("receiver_contact_profile" in r for r in c.values())
        assert {k for k,r in p.items() if r.get("receiver_contact_profile")}==ids.keys()
        summary[mode]=dict(previous=stats(b),previous_PFA=stats(p),rerun=stats(c),
            changed_vs_original=sum(c[i]!=b[i] for i in c),
            changed_vs_capture=sum(c[i]!=a[i] for i in c),
            status_changes_vs_PFA=sum(c[i]["safety_status"]!=p[i]["safety_status"] for i in c),
            changed_outside_chemistry=sum(c[i]!=p[i] for i in c.keys()-ids.keys()),
            pending_chemistry=sum(bool(c[i]["pending"]) for i in ids),
            policy_changes=sum(c[i]["policy"]!=b[i]["policy"] for i in c))
        for i,r in c.items():
            writer.writerow([mode,i,b[i]["safety_status"],p[i]["safety_status"],r["safety_status"],"|".join(r["missing"]),r!=b[i]])
summary["mode_differences"]=sum(dict(r,mode="joint")!=runs["joint"][i] for i,r in runs["standalone"].items())
(here/"comparison.json").write_text(json.dumps(summary,indent=2))
print(summary)



