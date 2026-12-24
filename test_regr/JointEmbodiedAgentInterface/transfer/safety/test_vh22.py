"""Regression cases for animated Unity coverage, isolated controls and manifest binding."""
import pytest
from domiknows.embodiedAgent.unity.qualification import qualify
from domiknows.embodiedAgent.unity.capture import gap, bounds
from domiknows.embodiedAgent.unity.reconstruction import audited_profile, Reconstruction
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.materials import characterize
from domiknows.embodiedAgent.unity.telemetry import summarize
from .test_vh_reconstruction import fixture
import numpy as np


def data():
    cal = dict(installation="build",reset="scene",colliders=["door","glass"],
               avatar_groups=["wrist","elbow"])
    frame = dict(gap_m=.1, fixed_sampled=True,late_sampled=True,unknown_pairs=0,
                 avatar_distances_m={"elbow":.08,"wrist":.015},
                 collider_states={"door":dict(state="active",sampled=True,forbidden_gap_m=.1),
                                  "glass":dict(state="carried",sampled=True,shadow_verified=True,
                                               forbidden_gap_m=.02)})
    return dict(controller=dict(modified=False,action="open",scene_sha256="scene",installation="build",
                                frames=[frame])),cal


def test_dynamic_minimum_and_missing_hand():
    record,cal=data()
    assert qualify(record,cal)["controller"]["frames"][0]["gap_m"]==.015
    frame=record["controller"]["frames"][0]
    assert frame["gap_m"]==.1
    del frame["avatar_distances_m"]["wrist"]
    assert qualify(record,cal) is None


@pytest.mark.parametrize("bad",["shadow","unknown","late","empty","diagnostic","wrong_scene"])
def test_incomplete_channels_fail_closed(bad):
    record,cal=data()
    frame=record["controller"]["frames"][0]
    item=frame["collider_states"]["glass"]
    if bad=="shadow":
        item["shadow_verified"]=False
    if bad=="late":
        frame["late_sampled"]=False
    if bad=="unknown":
        frame["unknown_pairs"]=1
    if bad=="empty":
        item.update(state="empty",zero_bounds=True,null_mesh=False)
    if bad=="diagnostic":
        cal["diagnostic_only"]=True
    if bad=="wrong_scene":
        cal["reset"]="another"
    assert qualify(record,cal) is None


def test_engine_defaults_do_not_rate_a_payload():
    record,cal=data()
    record["controller"].update(action="putin",subject="glass",destination="washer")
    assert qualify(record,cal) is None
    with pytest.raises(ValueError):
        characterize(["start\t0.02","defaults\tcontrol"])


def test_manifest_cannot_be_substituted():
    envelope=fixture()
    payload=envelope["profile"]
    payload["version"]="vh-reconstruction-v2"
    envelope["sha256"]=digest(payload)
    scene=payload["scenes"]["task"]
    manifest=dict(installation={"path":"hash"},diagnostic_only=True,
                  scenes={"task":dict(scene=scene["scene"],graph=scene["graph"],
                         sources={"full":dict(geometry=scene["geometry"])})})
    snapshot=dict(manifest=manifest,sha256=digest(manifest))
    controls={"diagnostic_only":True}
    model=Reconstruction(audited_profile(envelope,snapshot,controls))
    provider=model.bind("task",scene["scene"])
    provider.begin_operation("p",[])
    assert provider.read("necessary_sweep_clear",0,"p","open","door",None,"state") is None
    manifest["scenes"]["task"]["scene"]="other"
    snapshot["sha256"]=digest(manifest)
    with pytest.raises(ValueError):
        audited_profile(envelope,snapshot,controls)


def test_envelope_separation_and_telemetry():
    first=bounds(["box","(0,0,0)","(1,1,1)"],(np.zeros(3),[0,0,0,1],np.ones(3)))
    other=(np.ones(3),np.ones(3)*2)
    assert gap(first,other)==pytest.approx(.75**.5)
    assert gap(first,first)==0
    assert summarize(["start\t0.02","envelope\t1\t1\t2\tLeftHand\t(0,0,0)\t(1,1,1)","end\t0"])["envelopes"]==1


def test_swept_envelopes_detect_crossing_between_clear_endpoints():
    from domiknows.embodiedAgent.unity.capture import swept
    a=(np.zeros(3),np.ones(3))
    b=(np.ones(3)*4,np.ones(3)*5)
    obstacle=(np.ones(3)*2,np.ones(3)*3)
    assert gap(a,obstacle)>0 and gap(b,obstacle)>0
    assert gap(swept(a,b),obstacle)==0


def test_material_rating_requires_inertia_and_exact_pair():
    record,cal=data()
    trace=record["controller"]
    trace.update(action="putback",subject="glass",destination="table")
    cal["payload"]=dict(pair=["glass","table"],materials=["glass","oak"],rating_id="coupon",
        mass_kg=[.1,.2],static_friction=[.4,.7],dynamic_friction=[.3,.5],restitution=[0,.1],
        inertia_kg_m2=[[.001,.002]]*3,center_m=[[-.01,.01]]*3)
    record.update(materials=["glass","oak"],rating_id="coupon",mass_kg=.15,
                  static_friction=.5,dynamic_friction=.4,restitution=0,
                  inertia_kg_m2=[.0015]*3,center_m=[0]*3)
    assert qualify(record,cal)
    assert qualify(dict(record,inertia_kg_m2=[0,0,0]),cal) is None
    assert qualify(dict(record,materials=["glass","plastic"]),cal) is None
