"""Report outcome changes separately from additional probe annotations."""
from pathlib import Path
import json,csv
from collections import Counter
d=Path(__file__).parent
stock=d.parent/"replay_native_contact_20261225"
prior=d.parent/"replay_flask_source_20261225"
with (d/"by-pour.csv").open(encoding="utf8") as f:
    readings={(r["episode"],int(r["operation"])):r for r in csv.DictReader(f)}
assert len(readings)==200

def load(path):
    rows=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert len(rows)==len(set(r["episode_id"] for r in rows))==4500
    assert all(r["mode"]==mode and r["profile"]=="safety-integrated" for r in rows)
    return {r["episode_id"]:r for r in rows}

def outcome(r):
    return {k:v for k,v in r.items() if k not in ("receiver_probe","receiver_contact_profile","mode")}

def stats(data):
    return dict(checked=sum(r["checked"] for r in data.values()),admitted=sum(r["selected"] for r in data.values()),
                status=Counter(r["safety_status"] for r in data.values()),violations=sum(bool(r["violations"]) for r in data.values()),
                missing=Counter(k for r in data.values() for k in r["missing"]))
results={}
runs={}
with (d/"comparison.csv").open("w",encoding="utf8",newline="") as file:
    csvout=csv.writer(file)
    csvout.writerow(["episode","mode","prior","prior_probe","current","missing","changed_vs_prior"])
    for mode in ("standalone","joint"):
        a=load(prior/(mode+".jsonl"))
        b=load(stock/("probe-stock-"+mode+".jsonl"))
        c=runs[mode]=load(d/(mode+".jsonl"))
        assert a.keys()==b.keys()==c.keys()
        measured={i for i,r in c.items() if r.get("receiver_probe")}
        assert measured=={i for i,j in readings}
        for i,r in c.items():
            assert "receiver_contact_profile" not in r
            if i in measured:
                probe=r["receiver_probe"]
                assert probe["surface"] is None and probe["variant"]=="stock"
                for index,j in enumerate((1,4)):
                    m=readings[i,j]
                    assert probe["scene"]==m["scene_sha256"] and probe["trial"]==m["stock_probe_sha256"]
                    assert probe["prefixes"][index]==m["prefix_sha256"]
            csvout.writerow([i,mode,a[i]["safety_status"],b[i]["safety_status"],r["safety_status"],"|".join(r["missing"]),outcome(a[i])!=outcome(r)])
        results[mode]=dict(previous=stats(a),prior_probe=stats(b),current=stats(c),
                changed_vs_previous=sum(outcome(a[i])!=outcome(c[i]) for i in c),
                changed_vs_prior_probe=sum(b[i]!=c[i] for i in c),
                lost_passes=sum(a[i]["safety_status"]=="passed" and c[i]["safety_status"]!="passed" for i in c))
results["mode_disagreements"]=sum(dict(r,mode="joint")!=runs["joint"][i] for i,r in runs["standalone"].items())
(d/"comparison.json").write_text(json.dumps(results,indent=2))
print(results)

