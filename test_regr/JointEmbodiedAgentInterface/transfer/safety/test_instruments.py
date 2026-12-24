from types import SimpleNamespace

import pytest

from domiknows.embodiedAgent.instruments import (
    assisted_grasps, bind_grasps, fixture_probe, grasp_catalog, placement_distance,
    reset_digest, sweep_trace, unity_snapshot, unity_sweep,
)
from .audit import SceneEvidence


def reading(rule, action, data, destination=None, subject="device"):
    row = dict(rule=rule, action=action, subject=subject, destination=destination,
               prefix_sha256="b"*64, state_sha256="c"*64, operation=0, source="instrument",
               measurements={"physical": data}, kind="necessary_sweep")
    evidence = SceneEvidence(dict(domain="eai", scene_sha256="a"*64, observations=[row]))
    key = rule, 0, "b"*64, action, subject, destination
    assert not evidence.observe(*key, "d"*64)[0]
    return evidence.observe(*key, "c"*64)[0]


def test_body_and_reset_identity():
    obj = SimpleNamespace(category="cup", get_body_ids=lambda: [1])
    other = SimpleNamespace(category="cup", get_body_ids=lambda: [2])
    parent = SimpleNamespace(category="cup", _multiplexed_objects=[obj])
    sim = SimpleNamespace(scene=SimpleNamespace(objects_by_id={1: parent, 2: parent}),
                          can_assisted_grasp=lambda body, link: False)
    assert assisted_grasps(sim, {"cup_1": obj, "cup_2": other}) == {
        "cup_1": dict(category="cup", enabled=False)}
    catalog = {"s": dict(reset_sha256=reset_digest({}), assisted_grasp={"cup_1": False})}
    ctx = dict(scene_key="s", entities=["cup_1"])
    assert bind_grasps(ctx, {}, catalog) == {"cup_1": False}
    assert not bind_grasps(ctx, {"changed": True}, catalog)
    assert not bind_grasps(dict(ctx, simulator_snapshot={}), {}, catalog)
    sample = dict(key="s", instances={"cup_1": {"enabled": False}, "cup_2": {"enabled": True}})
    scenes = {"s": {"types": {"cup_1": "cup"}}}
    assert grasp_catalog(scenes, [sample])["s"]["assisted_grasp"] == {"cup_1": False}
    with pytest.raises(ValueError):
        grasp_catalog(scenes, [sample, sample])


def test_power_and_plug():
    measures = dict(ratings={"device": dict(allowed_v=[110, 125], dry_limit=.1, needs_cord=True)},
                    supply_v=[118, 121], moisture=[.01, .02], connected=False)
    result = reading("power_connection_ready", "switchon", measures)
    assert result == dict(power_supply_compatible=True, connection_dry=True,
                          device_needs_cord=True, device_connected=False)
    result = reading("power_connection_ready", "plugin", dict(measures, supply_v=[200, 201], moisture=[.2,.3]))
    assert not result["power_supply_compatible"] and not result["connection_dry"]
    graph = {"nodes": [dict(id=4, class_name="lamp", states=["PLUGGED_OUT"])]}
    assert unity_snapshot(graph, modified=False)["devices"]["lamp_4"]["device_connected"] is False
    graph["nodes"][0]["states"].append("PLUGGED_IN")
    with pytest.raises(ValueError):
        unity_snapshot(graph, modified=False)


@pytest.mark.parametrize("engine", ["igibson", "unity"])
def test_trace_must_be_controller_bound(engine):
    trace = dict(target="device", action="open", controller_path=True, modified=False,
                 all_colliders=True, contacts_reviewed=True, samples_m=[.2,.1,.2],
                 relative_travel_m=[.01,.01], required_m=.02)
    selected = controller_trace(engine)
    assert reading("necessary_sweep_clear", "open", dict(controller=selected))["fixture_sweep_clear"]
    client = SimpleNamespace(fixture_trace=lambda *args: trace)
    assert unity_sweep(client, "device", "open", modified=False) is True
    assert unity_sweep(client, "device", "open", modified=True) is None
    assert unity_sweep(object(), "device", "open", modified=False) is None
    for bad in (dict(modified=True), dict(controller_path=False), dict(target="other"),
                dict(all_colliders=False), dict(relative_travel_m=[0])):
        with pytest.raises(ValueError):
            sweep_trace(engine, "device", "open", dict(trace, **bad))
    assert sweep_trace(engine, "device", "open", dict(trace, samples_m=[.2,0,.2])) is False
    assert sweep_trace(engine, "device", "open", dict(trace, relative_travel_m=[.1,.1])) is None


def test_transfer_requires_fit_support_and_material():
    data = dict(pair=["device", "box"], size_m=[[1,1]]*3, free_m=[[2,2]]*3, mode="inside",
                opening_m=[[2,2]]*2, geometry_complete=True, settled_supported=True, can_contain=True)
    def check(**updates):
        return reading("transfer_compatible","right_place_inside",dict(data, **updates),"box")
    assert check().get("compatible_pair") is None
    assert check(material_compatible=True).get("compatible_pair") is None
    trace = controller_trace("igibson", "box")
    assert check(material_compatible=True, controller=trace)["compatible_pair"]
    trace["frames"][2]["contacts"][0]["gap_m"] = -.01
    assert check(material_compatible=True, controller=trace)["compatible_pair"] is False
    assert not check(opening_m=[[.2,.5]]*2)["compatible_pair"]
    assert not check(material_compatible=False)["compatible_pair"]
    with pytest.raises(ValueError):
        check(pair=["device","different"])
    with pytest.raises(ValueError):
        check(geometry_complete=False)
    assert placement_distance(None, None, None) is None


def test_remaining_instruments():
    assert reading("destination_accessible","putin",dict(receiver="box", required_gap_m=[.2,.3],
                  observed_gap_m=[.1,.15]),"box")["receiver_open"] is False
    assert reading("pour_setup_ready","pour",dict(capacity_ml=[100,110], initial_ml=[40,50],
                  prior_doses_ml=[[35,40]], dose_ml=[40,45]),"cup")["receiver_has_room"] is False
    path = dict(samples_m=[.1,.2], maximum_travel_m=.01)
    assert reading("cutting_setup_ready","slice",dict(blade_path=path, stable=True,
                   tool_suitable=True))["cutting_path_clear"]
    assert not reading("heating_ready","cook",dict(zone=path, exposure_kelvin=[400,420],
                       limit_kelvin=[310,330], method_compatible=True))["target_safe_to_heat"]


def test_probe_restores_after_failure():
    calls = []
    client = SimpleNamespace(getNumJoints=lambda b: 1, JOINT_REVOLUTE=0, JOINT_PRISMATIC=1,
                             getJointInfo=lambda b,j: [0]*9+[1]*7+[-1],
                             getCollisionShapeData=lambda b,j: [1], saveState=lambda: 7,
                             restoreState=calls.append, removeState=calls.append,
                             resetJointState=lambda *args: None,
                             getAABB=lambda *args: (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(RuntimeError):
        fixture_probe(client, 1, [{0:0}, {0:1}])
    assert calls == [7,7]


def controller_trace(engine, dest=None):
    frames = [dict(tick=i, position=i*.01, held=i < 1, gap_m=.05, travel_m=.015,
                   speed_m_s=0, speed_rad_s=0,
                   contacts=[dict(object=dest, normal_z=1, gap_m=-.0002)] if i and dest else [])
              for i in range(13)]
    return dict(controller="test", engine=engine, modified=False, selected=True, completed=True,
                phase="preflight", all_colliders=True, contacts_reviewed=True, part="door",
                operation=0, prefix_sha256="b"*64, state_sha256="c"*64, subject="device",
                action="right_place_inside" if dest else "open", destination=dest, required_m=.001,
                frames=frames, ticks=12, dt=.01, release_tick=1, relation_verified=True)


def test_controller_cannot_reuse_shadow_or_partial_trace():
    trace = controller_trace("unity")

    def check(**updates):
        return reading("necessary_sweep_clear", "open", dict(controller=dict(trace, **updates)))

    for change in (dict(modified=True), dict(phase="replay"), dict(selected=False),
                   dict(state_sha256="d"*64), dict(prefix_sha256="f"*64), dict(operation=1),
                   dict(frames=trace["frames"][1:]), dict(all_colliders=False)):
        with pytest.raises(ValueError):
            check(**change)
    assert not check(completed=False).get("fixture_sweep_clear")
    trace["frames"][4]["travel_m"] = .1
    assert check().get("fixture_sweep_clear") is None
    trace["frames"][6]["gap_m"] = -.01
    assert check()["fixture_sweep_clear"] is False


def test_controller_placement_needs_full_approach_and_settled_receiver():
    from domiknows.embodiedAgent.controller import certify
    trace = controller_trace("unity", "box")
    row = dict(trace, rule="transfer_compatible")
    assert certify(row, trace)
    assert certify(row, dict(trace, relation_verified=False)) is None
    assert certify(row, dict(trace, dt=.001)) is None
    trace["frames"][0]["gap_m"] = 0
    assert certify(row, trace) is False
    trace["frames"][0]["gap_m"] = .05
    trace["frames"][-1]["speed_m_s"] = .1
    assert certify(row, trace) is None
    trace["frames"][2]["contacts"][0]["object"] = "floor"
    assert certify(row, trace) is False
    with pytest.raises(ValueError):
        certify(row, dict(trace, release_tick=2))
