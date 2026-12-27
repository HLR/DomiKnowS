"""Counterexamples applied to the actual episode receipts."""
from pathlib import Path
from copy import deepcopy
import json
import pytest
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate
from test_regr.JointEmbodiedAgentInterface.transfer.safety.igibson_capabilities import physical_grip
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import SceneEvidence

root=Path(__file__).parent

def test_right_hand_only_at_lamp_prefix():
    catalog=json.loads((root/"complete.json").read_text())
    records=next(v["records"] for k,v in catalog.items() if k.startswith("rearranging_furniture"))
    grip=records[-2]
    observed=physical_grip(grip,records[0]["instances"])
    scene=SceneEvidence({})
    subject="chaise_longue_1"
    for hand in ("right_grasp","left_grasp"):
        scene.action_affordances[hand,subject]=({"target_supports_action":False},"iGibson reset body assisted-grasp eligibility")
    scene.friction_grasps.add(observed)
    def supports(prefix,action):
        return scene.observe("target_admits_action",4,prefix,action,subject,None)[0]["target_supports_action"]
    assert supports(observed[1],"right_grasp")
    assert not supports(observed[1],"left_grasp")
    assert not supports("stale","right_grasp")
    for field,value in [(1,[0,0,.039]),(2,[8]),(3,[14]),(4,[-.001]),(5,True)]:
        invalid=deepcopy(grip)
        invalid["ticks"][599][field]=value
        with pytest.raises(ValueError):
            physical_grip(invalid,records[0]["instances"])

@pytest.mark.parametrize("plan,idx",[("1004_2",4),("650_2",15),("850_1",10)])
def test_carried_clearance_needs_measured_gap(plan,idx):
    row=next(r for r in map(json.loads,(root/"trial-results.jsonl").read_text().splitlines()) if (r['plan'],r['index'])==(plan,idx))
    assert evaluate(row)=={"fixture_sweep_clear":True}
    m=row["measurement"]
    held,=m["carried"]
    assert held["phases"]==["WALK","OPEN"]
    for change in ({"grasp":False},{"samples":1},{"minimum_gap_m":0.0},{"screen":"overlap"}):
        m["carried"]=[dict(held,**change)]
        assert not evaluate(row)
    m["carried"]=[]
    assert not evaluate(row)
