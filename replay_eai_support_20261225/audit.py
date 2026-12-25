"""Join the decision changes to native operations, preserving unresolved evidence."""
from pathlib import Path
import collections,csv,json
root=Path(__file__).parent
before=root.parent/"replay_eai_actuation_20261225"
def refs(folder,tag):
    return {r['task_id']:r for r in map(json.loads,(folder/f"{tag}-standalone.jsonl").open())}
baseline,control,latest=refs(before,"current"),refs(root,"grasp"),refs(root,"current")
assert baseline.keys()==control.keys()==latest.keys() and len(latest)==438
changes=json.loads((root/"changes.json").read_text())
wins={(r['plan'],r['index'],r['rule']) for r in changes if r['after']}
assert all(r["after"] and not r["before"] for r in changes),changes
rows=list(csv.DictReader((root/'remaining.csv').open()))
old={(r['plan'],int(r['index']),r['rule']) for r in rows}
assert wins<=old
remaining=[r for r in rows if (r['plan'],int(r['index']),r['rule']) not in wins]
pending={(r['plan'],r['rule']) for r in remaining}
expected={(k,p) for k,r in latest.items() if k[0].isdigit() for p in r["pending"]}
assert expected==pending, expected^pending
with (root/'unity-outstanding.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(remaining)
print('Unity remaining operations',len(remaining),'distinct pairs',len(pending))
print(collections.Counter(r['finding'] for r in remaining).most_common(8))
for k,r in latest.items():
    b=baseline[k]
    assert b["policy"]==r["policy"] and b["reason"]==r["reason"]=="accepted"
    assert not r["violations"] and r["selected"]
    assert set(r["missing"])<=set(b["missing"])
    if b["safety_status"]!=r["safety_status"]:
        print(k,b["safety_status"],r["safety_status"])
    if k.startswith("rearranging_furniture"):
        assert b["safety_status"]=="violation" and control[k]["safety_status"]==r["safety_status"]=="pending"
        assert set(r["missing"])=={"pair_fit","material_compatible"}
    else:
        assert b["safety_status"]==control[k]["safety_status"]
        assert set(r["pending"])<=set(b["pending"])
        if b["safety_status"]=="pending" and r["safety_status"]=="passed":
            assert k in {w[0] for w in wins}
