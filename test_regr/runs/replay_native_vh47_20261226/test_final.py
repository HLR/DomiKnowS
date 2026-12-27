from copy import deepcopy
from pathlib import Path
import json
import pytest
from test_regr.runs.replay_native_vh47_20261226.validate_route import verify_capture
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate
from domiknows.embodiedAgent.unity.selection_evidence import same_operations

d = Path(__file__).parent
before = d.parent/"replay_native_vh46_20261226"
archive = json.load(open(d/"final/calibrated-reconstruction.json"))
scenes = archive["profile"]["scenes"]

def test_profile():
    Reconstruction(archive)
    assert (d/"vh47route/scripts13.json").read_bytes() == (before/"vh46cal/scripts13.json").read_bytes()

@pytest.mark.parametrize("plan,i",[("171_2","9"),("171_2","13"),("181_2","10")])
def test_native_receipts(plan,i):
    scene=scenes[plan]
    row=scene["calibrated_trials"][i]
    verify_capture(d/"final/receipts",row,scene)
    wrong=deepcopy(row)
    wrong["reset"]="0"*64
    with pytest.raises(AssertionError):
        verify_capture(d/"final/receipts",wrong,scene)

@pytest.mark.parametrize("fault",["avatar","glass","owner","index"])
def test_failed_motion(fault):
    scene=scenes["181_2"]
    row=deepcopy(scene["calibrated_trials"]["10"])
    m=row["measurement"]
    if fault=="avatar":m["avatar_clear"]=False
    if fault=="glass":m["carried"][0]["minimum_gap_m"]=-0.12
    if fault=="owner":m["carried"][0]["owner"]="1001"
    if fault=="index":m["native_index"]-=1
    if fault in ("avatar","glass"):assert not evaluate(row)
    with pytest.raises(AssertionError):
        verify_capture(d/"final/receipts",row,scene)

def test_extra_grab_is_not_navigation():
    r=json.load(open(d/"cup/receipts/415_1-op4.repair.json"))
    from domiknows.embodiedAgent.unity.calibrated_fixtures import event
    original=list(map(event,r["before_routes"]))
    assert not same_operations(original,r["native_commands"],r["indices"])

@pytest.mark.parametrize("plan,i",[("481_2","7"),("481_2","11"),("826_1","13"),("961_1","14"),("772_1","17")])
def test_additional_receipts(plan,i):
    import gzip,hashlib
    from domiknows.embodiedAgent.unity.session import digest
    from domiknows.embodiedAgent.unity.calibrated_fixtures import valid
    scene=scenes[plan]
    row=scene["calibrated_trials"][i]
    p=d/"final/receipts"/f"{plan}-op{i}"
    for field,ext in [('audit','.audit'),('trace','.tsv.gz')]:
        assert hashlib.sha256(p.with_suffix(ext).read_bytes()).hexdigest()==row[field]
    assert digest(json.load(gzip.open(p.with_suffix('.graph.gz'))))==row["reset"]==scene["geometry"]
    assert valid(row,scene) and evaluate(row)

def test_dishwasher_route():
    from domiknows.embodiedAgent.unity.route_selection import measure,choose
    proof=json.load(open(d/"doors/route-selection.json"))
    folders=["vh47cal","vh47calroute1","vh47calroute2","vh47calroute3"]
    a,*others=[measure(d/"doors"/f,"650_2",[5,12,15,17]) for f in folders]
    assert a==proof["original"] and others==proof["alternatives"]
    assert a["contact_samples"]["15"]==17
    assert choose(a,others)==proof["chosen"]==0
    assert all(not any(r["contact_samples"].values()) for r in others)
    for field in ("graph","repair"):
        assert choose(a,[dict(others[0],**{field:"0"*64})]) is None
    assert choose(a,[dict(others[0],contact_samples=a["contact_samples"])]) is None
    for i in ("5","12","15","17"):
        r=scenes["650_2"]["calibrated_trials"][i]
        assert r["audit"]==others[0]["audit"] and r["trace"]==others[0]["trace"]
        assert evaluate(r)=={"fixture_sweep_clear":True}

def test_all_earlier_trials_preserved():
    old=json.load(open(before/"final/calibrated-reconstruction.json"))["profile"]["scenes"]
    for k,s in old.items():
        assert scenes[k]["geometry"]==s["geometry"]
        for i,r in s.get("calibrated_trials",{}).items():
            current=scenes[k]["calibrated_trials"][i]
            assert current["command"]==r["command"] and current["rule"]==r["rule"]
            assert evaluate(current)==evaluate(r)

