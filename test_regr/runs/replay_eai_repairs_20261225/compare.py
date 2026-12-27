"""Compare by exact EAI task id, including safety evidence, policy and reason."""
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).parent
prior = root.parent/"replay_document_bindings_20261225"
cases = json.loads((root/"clauses.json").read_text())
assert len(cases)==13
def read(path, mode):
    rows = {}
    for line in path.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        if "task_id" not in row:
            continue
        key=row.pop("task_id")
        assert key not in rows and row.pop("mode")==mode
        if path.parent==root:
            assert row.pop("reference_variant")=="behavior-repaired-v1"
        rows[key]=row
    assert len(rows)==438, (path,len(rows))
    return rows

def summary(rows):
    return dict(reasons=Counter(r["reason"] for r in rows.values()),
                admitted=sum(r.get("selected",r["reason"]=="accepted") for r in rows.values()),
                statuses=Counter(r["safety_status"] for r in rows.values() if "safety_status" in r))

report={}
detail={}
for profile in ("bench","safe"):
    for mode in ("standalone","joint"):
        name=f"{profile}-{mode}"
        before=read(prior/f"{name}.jsonl",mode)
        after=read(root/f"final-{name}.jsonl",mode)
        assert before.keys()==after.keys()
        if mode=="standalone":
            standalone=(before,after)
        differences=[k for k in after if before[k]!=after[k]]
        mode_delta=[k for k in after if standalone[1][k]!=after[k]]
        report[name]=dict(before=summary(before),after=summary(after),changed=len(differences),
                          unexpected=[k for k in differences if k not in cases],
                          mode_delta=mode_delta,
                          policy_changed=sum(before[k]["policy"]!=after[k]["policy"] for k in after))
        print(name,json.dumps(report[name])[:600])
        detail[name]={k:dict(before=before[k],after=after[k]) for k in differences}
for name, data in [("comparison", report),("by-case",detail)]:
    (root/f"{name}.json").write_text(json.dumps(data,indent=2))
for name,r in report.items():
    assert not (r["mode_delta"] or r["unexpected"] or r["policy_changed"])
    assert r["after"]["admitted"]==438
    assert r["changed"]==(11 if name.startswith("bench") else 13)
