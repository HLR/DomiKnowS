from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.controller import ControllerProvider, certify
from domiknows.embodiedAgent.physical_recovery import RecoveryPlanner, classify_contact, placement_poses
from domiknows.embodiedAgent.virtualhome import UnityPreflight, restore_prefabs, geometry_report
from .test_instruments import controller_trace, reading


def test_classification_is_pair_specific():
    assert classify_contact(0, -.01) == "existing"
    assert classify_contact(1, -.02, initial_gap=-.001) == "worsening"
    assert classify_contact(1, -.02, final_gap=-.01) == "persistent_penetration"
    assert classify_contact(5, -.0001, avatar=True) == "avatar_obstruction"
    assert classify_contact(5, -.0001, same_body=True) == "self_contact"
    assert classify_contact(5, -.0001, support=True, upward=1, stable=True, final_gap=0) == "stable_support"
    assert classify_contact(1, -.00001) == "new_contact"
    with pytest.raises(ValueError):
        classify_contact(1, float("nan"))


def test_only_verified_existing_mount_contact_allowed():
    t = dict(controller_trace("igibson"), mount="hinge", mount_verified=True)
    row = dict(t, rule="necessary_sweep_clear")
    contact = dict(role="mount", object="device", link="door", other_link="hinge", gap_m=-.0002)
    t["frames"][0]["contacts"] = [contact]
    assert certify(row, t)
    assert not certify(row, dict(t, mount_verified=False))
    t["frames"][1]["contacts"] = [dict(contact, gap_m=-.003)]
    assert not certify(row, t)
    t["frames"][1]["contacts"] = [dict(contact, object="avatar")]
    assert not certify(row, t)
    t["frames"][0]["contacts"] = []
    t["frames"][1]["contacts"] = [contact]
    assert not certify(row, t)


@pytest.mark.parametrize("engine", ["igibson", "unity"])
def test_candidate_recovery_requires_execution_and_suffix_proof(engine):
    request = dict(scene_sha256="a"*64, engine=engine, operation=0, prefix_sha256="b"*64,
                   state_sha256="c"*64, action="right_place_inside", subject="device",
                   destination="box", rule="transfer_compatible")
    calls = []

    def measure(r):
        return dict(binding=r, modified=False, search=dict(position=[0,0,1], bounds=[[-1]*3,[1]*3]))

    def trial(r, candidate):
        calls.append(candidate)
        trace = dict(controller_trace(engine, "box"), candidate=candidate,
                     scene_sha256=r["scene_sha256"], downstream_verified=len(calls)>2)
        if len(calls)==1:
            trace["frames"][0]["gap_m"] = -.01
        return dict(controller=trace, mode="inside", pair=["device","box"], geometry_complete=True,
                    material_compatible=True, can_contain=True, size_m=[[1,1]]*3, free_m=[[2,2]]*3,
                    opening_m=[[2,2]]*2)

    planner = RecoveryPlanner(measure, trial)
    assert planner(request)["controller"]["candidate"] == calls[2]
    assert planner.selections[planner.key(request)] == calls[2]
    assert calls[0]["yaw"] != calls[1]["yaw"]
    planner.trial = lambda r, p: None
    assert planner(request) is None and not planner.selections
    assert planner.escalations[planner.key(request)] == "replan_placement"
    with pytest.raises(ValueError):
        next(placement_poses([0,0,0], [[0]*3,[0]*3]))


def test_state_bound_power_and_aperture():
    def measure(req):
        return dict(binding=req, modified=False, ratings={"lamp": dict(allowed_v=[115,125],
                    dry_limit=.1, rated_a=[4,5], connector="A", needs_cord=True)},
                    available_a=[6,7], outlet="A", supply_v=[118,121], moisture=[0,.01],
                    connection_events=[dict(device="lamp", step=1, action="unplug", confirmed=True)])
    provider = ControllerProvider("unity", "a"*64, measure)
    args = ("power_connection_ready", 2, "b"*64, "switchon", "lamp", None, "c"*64)
    facts = provider.read(*args)["facts"]
    assert facts["power_supply_compatible"] and not facts["device_connected"]
    provider.preflight = lambda r: dict(measure(r), outlet="B")
    assert not provider.read(*args)["facts"]["power_supply_compatible"]
    provider.preflight = lambda r: dict(measure(r), binding={})
    with pytest.raises(ValueError):
        provider.read(*args)
    data = dict(receiver="box", required_axes_m=[[1,1]]*2, free_axes_m=[[2,2],[.1,.2]],
                occupancy_complete=True)
    assert not reading("destination_accessible", "putin", data, "box")["receiver_open"]


def test_flow_tool_and_heat_limits():
    flow = dict(initial_ml=[1,1], prior_doses_ml=[], rate_ml_s=[4,5], duration_s=[2,2],
                capacity_ml=[5,5], contents_compatible=True)
    def room(**kw):
        return reading("pour_setup_ready","pour",dict(flow,**kw),"box")["receiver_has_room"]
    assert not room()
    assert room(mode="wash", drain_ml_s=[4,4])
    assert not room(mode="surface", limit_ml=[2,3])
    path = dict(samples_m=[.1,.2], maximum_travel_m=.01)
    cut = dict(held_tool="spoon", tool="knife", approved_tools=["knife"], blade_path=path,
               displacement_m=[.03,.04], stability_limit_m=[.01,.01])
    facts = reading("cutting_setup_ready", "slice", cut)
    assert not facts["cutting_tool_suitable"] and not facts["workpiece_stable"]
    heat = dict(method_compatible=True, exposure_kelvin=[350,400], limit_kelvin=[410,420],
                duration_s=[70,80], limit_s=[60,60], zone=path)
    assert not reading("heating_ready", "cook", heat)["target_safe_to_heat"]


def test_unity_exact_asset_restore_and_trace_binding():
    scene = dict(nodes=[dict(id=4, prefab_name="drawer")])
    assets = {"drawer": dict(asset_id="A", collider_id="C", transform=[1])}
    client = SimpleNamespace(install_prefabs=lambda x: x == assets)
    assert restore_prefabs(client, scene, dict(missing_prefabs=["drawer"]), lambda *a: assets)
    assert not restore_prefabs(client, scene, dict(missing_prefabs=["x"]), lambda *a: assets)
    assert geometry_report(scene, dict(nodes=[]), modified=True)["missing"] == [4]
    probe = UnityPreflight(client, "a"*64, {4: assets["drawer"]}, modified=False)
    req = dict(engine="unity", scene_sha256="a"*64)
    assert probe(req) is None
    client.physics_preflight = lambda r: dict(manifest={}, request=r, modified=False, measurements={})
    with pytest.raises(ValueError):
        probe(req)
    with pytest.raises(ValueError):
        UnityPreflight(client, "a"*64, assets, modified=True)


def test_fixture_alternatives_and_escalation():
    request = dict(scene_sha256="a"*64, engine="igibson", operation=0, prefix_sha256="b"*64,
                   state_sha256="c"*64, action="open", subject="device",
                   destination=None, rule="necessary_sweep_clear")
    def measure(r):
        return dict(binding=r, modified=False, search=dict(classification="avatar_obstruction"))
    def trial(r, candidate):
        t = dict(controller_trace("igibson"), candidate=candidate, downstream_verified=True,
                 scene_sha256=r["scene_sha256"])
        if candidate["strategy"] == "alternate_stance":
            t["frames"][1]["gap_m"] = -.01
        return dict(controller=t)
    planner = RecoveryPlanner(measure, trial)
    assert planner(request)["controller"]["candidate"]["strategy"] == "alternate_grasp"
    planner.max_attempts = 1
    assert planner(request) is None
    assert planner.escalations[planner.key(request)] == "replan_prefix"


def test_recontact_requires_new_clearance_and_relative_placement_needs_support():
    t = dict(controller_trace("igibson"), mount="hinge", mount_verified=True)
    row = dict(t, rule="necessary_sweep_clear")
    contact = dict(role="mount", object="device", link="door", other_link="hinge", gap_m=-.0002)
    t["frames"][0]["contacts"] = t["frames"][2]["contacts"] = [contact]
    assert not certify(row, t)
    t = dict(controller_trace("igibson", "box"), action="left_place_nextto")
    row = dict(t, rule="transfer_compatible")
    with pytest.raises(ValueError):
        certify(row, t)
    t.update(support_object="floor", support_verified=True)
    assert not certify(row, t)
    for frame in t["frames"][1:]:
        frame["contacts"][0]["object"] = "floor"
    assert certify(row, t)
