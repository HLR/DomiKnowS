"""Identify the failed geometric check using diagnostic scene reductions only."""
from pathlib import Path
import json
import csv
from collections import Counter
import numpy as np
from domiknows.embodiedAgent.placement import bind_scene, PlacementScene

here = Path(__file__).parent
assets = json.loads((here.parent/'test_regr/JointEmbodiedAgentInterface/transfer/safety/placement_catalog.json').read_text())
cases = {i:checks for i,missing,checks in map(json.loads,(here/'diagnostic.jsonl').read_text().splitlines()) if 'pair_fit' in missing}
counts=Counter()
with (here/'placement-review.csv').open('w',newline='',encoding='utf8') as out:
    w=csv.writer(out)
    w.writerow(['episode_id','operation','source','receiver','receiver_tilt_deg','finding'])
    for line in (here.parent/'replay_fit_20261224/inventory.jsonl').read_text().splitlines():
        key,cs,plan=json.loads(line)
        if key not in cases:
            continue
        meta={'geometry':[(c['name'],c['class'],c['xml_path'],c['position'],c['orientation']) for c in cs]}
        scene=bind_scene(meta,{c['name']:c['class'] for c in cs},assets)
        reserved={}
        for check in cases[key]:
            ground=check['grounding']
            source,target=ground['source'],ground['destination']
            obj,receiver=scene.bodies[source],scene.bodies[target]
            action=check['transfer_action']
            witness=scene.witness(source,target,action,reserved)
            if 'pair_fit' not in check.get('missing_evidence',[]):
                assert witness is not None
                reserved[source]=(target,*witness)
                continue
            assert witness is None
            up=receiver.axes[2,2]
            alone=PlacementScene({source:obj,target:receiver},{})
            if up<=0:
                cause='receiver opening faces down'
            elif reserved and scene.witness(source,target,action,{}) is not None:
                cause='previously reserved space prevents placement'
            elif alone.witness(source,target,action,{}) is not None:
                cause='fit only demonstrated after removing surrounding obstacles'
            else:
                cause='no qualifying orientation even with surrounding obstacles removed'
            counts[cause]+=1
            w.writerow([key,check['operation'],source,target,round(np.degrees(np.arccos(np.clip(up,-1,1))),2),cause])
            break
print(counts)

