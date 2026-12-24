"""Replay identity and counterexamples for reconstructed fixtures."""
import pytest
from domiknows.embodiedAgent.unity.commands import sources, bind
from domiknows.embodiedAgent.unity.reconstruction import metered, Fixtures
from domiknows.embodiedAgent.unity.motion import assess
from domiknows.embodiedAgent.unity.telemetry import summarize


@pytest.mark.parametrize("action", ["putin","putback","pour"])
def test_source_survives_two_equal_class_objects(action):
    b = sources(["[WALK] <room> (1.7)", "["+action+"] <cup> (2.91) <sink> (1.15)"])
    held = {"left":"cup_91", "right":"cup_92"}
    assert bind(b,1,action,("sink_15",),held)==("sink_15","cup_91")
    assert bind(b,1,action,("sink_16",),held) is None
    assert bind(b,1,action,("sink_15",),{"right":"cup_92"}) is None
    assert bind(b,0,action,("sink_15",),held) is None


def test_separate_reservoir_cannot_ignore_existing_water():
    receiver = dict(occupied=True,separate_tank=True,tank_water=["water_5"])
    assert metered("water_5","coffe_maker_9",receiver)["receiver_has_room"]
    assert metered("water_6","coffe_maker_9",receiver) is None
    assert metered("dish_soap_5","coffe_maker_9",receiver) is None


def test_cord_model_is_opt_in_and_invalidated_by_unplug():
    scene = dict(geometry="g", bindings={"computer_1":dict(switch=True,wet=False,fixed_supply=True)})
    def check(v,prefix):
        f = Fixtures(scene,"h",v)
        f.begin_operation("p",prefix)
        return f.read("power_connection_ready",len(prefix),"p","switchon","computer_1",None,"state")["facts"]
    assert "device_needs_cord" not in check("vh-reconstruction-v1",[])
    assert check("vh-reconstruction-v2",[])["device_needs_cord"] is False
    assert "device_needs_cord" not in check("vh-reconstruction-v2",[("plugout",["computer_1"])])


def test_wrong_marker_and_unverified_mount_are_not_clearance():
    trace = ["start\t0.02","part\t11\t2","part\t12\t2","action\t0\tPUTBACK",
             "disabled\t11\t0\t0\t0\t0\t0\t0\t1\t1\t1\t1",
             "disabled\t11\t1\t0\t0\t0\t0\t0\t1\t1\t1\t1","shadow\t11\t12\t0.002","end\t0"]
    assert summarize(trace)["shadow_contacts"]==1
    req = dict(rule="transfer_compatible",index=0,command="[PUTIN] <egg> (2) <box> (5)")
    row, = assess(trace,[req])
    assert row["disabled_moving"]==1 and row["diagnostic_only"]
    assert row["penetration_m"]=={"mount_candidate":.002}
    assert "exact_action" in row["missing"] and "support" in row["missing"]
    with pytest.raises(ValueError):
        summarize(trace[:-1]+["disabled\t11\t1"])


def test_fixture_requires_matching_mount_and_both_stops():
    from domiknows.embodiedAgent.unity.calibration import fixture_endpoints
    spec = dict(subject="fridge_4", part="door", mount="hinge", closed=0, open=1.5, tolerance=.01)
    trace = dict(subject="fridge_4", part="door", mount="hinge", action="open",
                 frames=[dict(position=0),dict(position=1.2)])
    assert not fixture_endpoints(trace,spec)
    trace["frames"][-1]["position"]=1.5
    assert fixture_endpoints(trace,spec)
    with pytest.raises(ValueError):
        fixture_endpoints(dict(trace,mount="wall"),spec)


def test_material_and_disabled_shape_coverage():
    from domiknows.embodiedAgent.unity.calibration import placement_samples
    spec = dict(pair=["cup_1","table_3"],action="putback",materials=["glass","wood"],compatible=True)
    frame = dict(payload_sampled=False,receiver_sampled=True)
    result = dict(pair=spec["pair"], materials=spec["materials"],mode="support",settled_supported=True,
                  geometry_complete=True, controller=dict(subject="cup_1",destination="table_3",
                  action="putback",frames=[frame]))
    assert not placement_samples(result,spec)
    frame["payload_sampled"]=True
    assert not placement_samples(dict(result,materials=["glass","cloth"]),spec)
    assert placement_samples(result,spec)
    assert result["material_compatible"] is True
