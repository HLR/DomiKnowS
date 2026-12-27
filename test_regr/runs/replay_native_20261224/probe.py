from pathlib import Path
import json
from collections import Counter
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import planning_evidence
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import audit_vlabench
d=Path(__file__).parent
counts=Counter()
import csv
ids={r['episode_id'] for r in csv.DictReader((Path(__file__).resolve().parent.parent / "replay_pending_20261224" / "placement-review.csv").open())}
with (d/'diagnostic.jsonl').open('w',encoding='utf8') as out:
    for l in (d.parent/'replay_fit_20261224'/'inventory.jsonl').read_text().splitlines():
        id,cs,plan=json.loads(l)
        if id not in ids:continue
        t=id.split('/')[1]
        meta=_safety_metadata(t,"",cs)
        entities=[c["name"] for c in cs]
        _,ev=planning_evidence('vlabench',dict(entity_table=entities,safety_metadata=meta),None)
        audit=audit_vlabench(plan,entities,ev,None)
        ev.planning.annotate(audit.checks)
        checks=[c for c in audit.checks if c['rule']=='transfer_compatible']
        miss=sorted({m for c in checks for m in c.get('missing_evidence',[])})
        counts[t.split('_common')[0].replace('_spatial','').replace('_semantic',''),tuple(miss)]+=1
        print(json.dumps([id,miss,checks]),file=out)
print(counts)

