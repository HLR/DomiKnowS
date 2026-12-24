from pathlib import Path
import json
from collections import Counter
import numpy as np
from domiknows.embodiedAgent.placement import bind_scene, GAP, support_slot

d = Path(__file__).parent
catalog=json.loads(Path("test_regr/JointEmbodiedAgentInterface/transfer/safety/placement_catalog.json").read_text())
counts=Counter()
data={e:cs for e,cs,_ in map(json.loads,(d/"inventory.jsonl").read_text().splitlines())}

def reason(e,cs,checks):
    classes={c["name"]:c["class"] for c in cs}
    geometry=[(c["name"],c["class"],c["xml_path"],c["position"],c["orientation"]) for c in cs]
    scene=bind_scene({"geometry":geometry},classes,catalog)
    if not scene:
        return "missing scene"
    check=next(c for c in checks if "pair_fit" in c.get("missing_evidence",[]))
    source,target=map(check["grounding"].get, ("source","destination"))
    obj=scene.bodies[source]
    dst=scene.bodies[target]
    if dst.axes[2,2]<.995:
        return "receiver tilted beyond verified range"
    size=np.sort(np.ptp(obj.asset["bounds"],axis=0))
    if obj.kind=="Toy":
        solids=np.array(dst.asset["solids"])
        floor=solids[:,1,2].min()
        if max(size)/2+GAP>=min(hi[2] for lo,hi in solids if hi[2]>floor+GAP)-floor:
            return "toy center below rim unproven"
        local=type(scene)({source:obj,target:dst},{})
        if local.witness(source,target,"place",{}) is None:
            return "toy envelope cannot clear opening in tested orientations"
        return "toy slot obstructed by other bounds"
    if dst.kind=="Vase":
        if obj.asset["stem"][0]+GAP>=dst.asset["opening"]:
            return "stem clearance unproven"
        return "flower clearance obstructed by other bounds"
    if dst.kind=="Counter":
        return "no free flat tool slot among obstacles"
    if dst.kind=="Plate":
        if support_slot(dst.asset,size[:2]/2,[]) is None:
            return "footprint outside usable area in tested orientations"
        return "no free slot among obstacles or earlier placements"
    return "other"

res={}
for e,miss,checks in map(json.loads,(d/"diagnostic.jsonl").read_text().splitlines()):
    if "pair_fit" in miss:
        res[e]=reason(e,data[e],checks)
        counts[res[e]]+=1
print(counts)
(d/"causes.json").write_text(json.dumps(res,indent=2))

