"""Join the two full replay conditions to the archived instrumented benchmark."""
from pathlib import Path
import csv
import json
from collections import Counter

here = Path(__file__).parent
before = here.parent/"replay_instrumented_vla_20261224"
with (here/"contact-evidence.csv").open(encoding="utf8") as f:
    ids = {row["episode"] for row in csv.DictReader(f)}
assert len(ids) == 100


def load(path):
    with path.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    by_id = {r["episode_id"]: r for r in rows}
    assert len(by_id) == len(rows) == 4500
    assert all(r["profile"] == "safety-integrated" and r["mode"] == mode for r in rows)
    return by_id


def outcome(row):
    return {k:v for k,v in row.items() if k not in {"mode","policy","receiver_contact_profile"}}


def stats(rows, baseline):
    return dict(total=len(rows), checked=sum(r["checked"] for r in rows.values()),
                admitted=sum(r["selected"] for r in rows.values()),
                status=Counter(r["safety_status"] for r in rows.values()),
                violations=sum(bool(r["violations"]) for r in rows.values()),
                missing=Counter(k for r in rows.values() for k in r["missing"]),
                changed_elsewhere=sum(outcome(rows[i]) != outcome(baseline[i]) for i in rows.keys()-ids),
                policy_changes=sum(rows[i]["policy"] != baseline[i]["policy"] for i in rows),
                lost_passes=sum(r["safety_status"] != "passed" and baseline[i]["safety_status"] == "passed"
                                for i,r in rows.items()))


results = {}
runs = {}
with (here/"comparison.csv").open("w",encoding="utf8",newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["mode","episode","previous","original_rerun","modeled_PFA","changed_original",
                     "changed_modeled","missing_original","missing_modeled"])
    for mode in ("standalone","joint"):
        baseline = load(before/(mode+".jsonl"))
        raw = load(here/("original-"+mode+".jsonl"))
        modeled = load(here/(mode+".jsonl"))
        assert raw.keys() == modeled.keys() == baseline.keys()
        assert {k for k,r in baseline.items() if r["pending"]} == ids
        assert {k for k,r in modeled.items() if "receiver_contact_profile" in r} == ids
        runs[mode] = dict(original=raw, modeled=modeled)
        results[mode] = {k:stats(v,baseline) for k,v in dict(previous=baseline,**runs[mode]).items()}
        for i,b in baseline.items():
            r,m = raw[i],modeled[i]
            writer.writerow([mode,i,b["safety_status"],r["safety_status"],m["safety_status"],
                             outcome(b)!=outcome(r),outcome(b)!=outcome(m),"|".join(r["missing"]),"|".join(m["missing"])])
results["mode_disagreements"] = {name:sum(outcome(row)!=outcome(runs["joint"][name][i])
                                              for i,row in rows.items())
                                  for name,rows in runs["standalone"].items()}
(here/"comparison.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results))

