from pathlib import Path
import json
from domiknows.embodiedAgent.native_clearance import load_hulls
from domiknows.embodiedAgent.insertion import axial_slot
from domiknows.embodiedAgent.placement import bind_scene
d=Path("test_regr/JointEmbodiedAgentInterface/transfer/safety")
hulls=load_hulls(d/"native_hulls.npz")
assets=json.loads((d/"placement_catalog.json").read_text())
remaining={r["episode_id"] for r in map(json.loads,(Path(__file__).resolve().parent.parent / "replay_pending_20261224" / "standalone.jsonl").read_text().splitlines()) if "pair_fit" in r["missing"]}
def cases():
 for row in (Path(__file__).resolve().parent.parent / "replay_fit_20261224" / "inventory.jsonl").read_text().splitlines():
    i,cs,p=json.loads(row)
    if i not in remaining:continue
    scene=bind_scene({'geometry':[[c[k] for k in ('name','class','xml_path','position','orientation')] for c in cs]}, {c["name"]:c["class"] for c in cs},assets)
    yield i,cs,p,scene
if __name__=="__main__":
 for i,cs,p,scene in cases():
    if "flower" in i:print(i,axial_slot(scene,cs[p[0]['params']['target_entity_name']]['name'],cs[1]['name'],hulls))

