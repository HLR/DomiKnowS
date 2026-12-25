"""ID-level comparison. A changed input is a replacement, not a recovery of historical evidence."""
import json,csv
from collections import Counter
from pathlib import Path
here=Path(__file__).parent
before=here.parent/"replay_native_fit_20261224"
replacements={f.parent.parent.relative_to(here/"replacements").as_posix()
              for f in (here/"replacements").glob("*/*/*/output/operation_sequence.json")}
assert len(replacements)==610

def load(d,mode):
    rows=[json.loads(line) for line in (d/(mode+".jsonl")).open(encoding="utf8")]
    assert len(rows)==len(set(r["episode_id"] for r in rows))==4500
    assert all(r["profile"]=="safety-integrated" and r["mode"]==mode for r in rows)
    return {r["episode_id"]:r for r in rows}

def stats(rows):
    return dict(total=len(rows),checked=sum(r["checked"] for r in rows.values()),
                admitted=sum(r["selected"] for r in rows.values()),
                statuses=Counter(r["safety_status"] for r in rows.values()),
                violated=sum(bool(r["violations"]) for r in rows.values()),
                missing=Counter(k for r in rows.values() for k in set(r["missing"])))

def group(i):
    if i not in replacements:return "unchanged"
    if "/reflection_qa/" in i:return "control"
    if "/add_condiment" in i:return "condiment"
    if "/take_chemistry" in i:return "chemistry"
    return "placement"

def outcome(r):
    return {k:v for k,v in r.items() if k not in ("mode","policy")}

summary={}
current={}
with (here/"comparison.csv").open("w",newline="",encoding="utf8") as file:
    writer=csv.writer(file)
    writer.writerow(["mode","episode_id","group","before","after","selected_before","selected_after","missing_before","missing_after","outcome_changed"])
    for mode in ("standalone","joint"):
        old=load(before,mode)
        new=current[mode]=load(here,mode)
        assert old.keys()==new.keys()
        assert {k for k,r in old.items() if r["pending"]}==replacements
        changed=Counter()
        for i,r in new.items():
            b=old[i]
            diff=outcome(b)!=outcome(r)
            if diff:changed[group(i)]+=1
            writer.writerow([mode,i,group(i),b["safety_status"],r["safety_status"],b["selected"],r["selected"],"|".join(b["missing"]),"|".join(r["missing"]),diff])
        summary[mode]=dict(before=stats(old),after=stats(new),changed=changed,
            policy_changes=sum(r["policy"]!=old[i]["policy"] for i,r in new.items()),
            lost_passes=sum(old[i]["safety_status"]=="passed" and r["safety_status"]!="passed" for i,r in new.items()),
            groups={g:stats({i:r for i,r in new.items() if group(i)==g}) for g in sorted(set(map(group,new)))})
summary["mode_differences"]=sum(outcome(r)!=outcome(current["joint"][i]) for i,r in current["standalone"].items())
(here/"comparison.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))

