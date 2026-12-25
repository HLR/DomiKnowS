"""Calibrated scene and actuator evidence stays bound to its native movement."""

import numpy as np
import pytest

from domiknows.embodiedAgent.unity.calibrated_fixtures import SWEEP, evaluate
from domiknows.embodiedAgent.unity.fixture_reset import (
    calibrated_shells,
    drive_plan,
    fixture_mounts,
    translate,
)
from domiknows.embodiedAgent.unity.fixture_trials import drive_endpoints, separate_lamps
from domiknows.embodiedAgent.unity.geometry import travel
from domiknows.embodiedAgent.unity.payload_trials import admissible
from domiknows.embodiedAgent.unity.scan import refined_track


def test_pinned_mount():
    scene = {
        "nodes": [{"id": 289, "prefab_name": "PRE_APP_Fridge_01_06"}],
        "edges": [
            {"from_id": 10, "to_id": 289, "relation_type": "INSIDE"},
            {"from_id": 12, "to_id": 10, "relation_type": "ON"},
        ],
    }
    script = ["[OPEN] <freezer> (1.289)"]
    assert list(fixture_mounts(script, scene)) == [
        "289 PRE_APP_Fridge_01_06 -0.12 10 12"
    ]
    scene["nodes"][0]["prefab_name"] = "other"
    assert not list(fixture_mounts(script, scene))


def test_reset_lid():
    cmd = "[OPEN] <toilet> (1.37)"
    assert translate([cmd], False, True) == ([cmd], [0])
    assert translate([cmd], False, True, True) == (
        ["[CLOSE] <toilet> (1.37)", cmd],
        [1],
    )


def test_preserve_shell_identity():
    s = {
        "nodes": [
            {"id": 1001, "class_name": "washing_machine"},
            {"id": 1002, "class_name": "electrical_outlet"},
        ],
        "edges": [],
    }
    text, changed = calibrated_shells(s, "[OPEN] <washing_machine> (1.1001)")
    assert text == "[OPEN] <dishwasher> (1.1001)"
    assert (
        changed[1001]["original"] == "washing_machine"
        and s["nodes"][1]["class_name"] == "electrical_outlet"
    )


def test_plug_drive_requires_socket_state():
    s = {
        "nodes": [
            {
                "id": 7,
                "class_name": "light",
                "states": ["PLUGGED_OUT"],
                "properties": ["HAS_PLUG"],
            }
        ],
        "edges": [],
    }
    cmd = "[PLUGIN] <light> (7)"
    assert drive_plan([cmd], s) == (["[WALK] <light> (7)"], ["0 plug 7"], [0])
    s["nodes"][0]["states"] = []
    assert drive_plan([cmd], s) == ([cmd], [], [0])


@pytest.mark.parametrize(
    "event,spec,value",
    [("pull", "1 pull 7", "0.04"), ("plugin", "1 plug 7", "engaged")],
)
def test_actuation(event, spec, value):
    repair = {"indices": [1, 2], "drives": [spec]}
    events = [[event, ["object_7"]]]
    good = f"drive-complete\t{spec}\t{value}"
    assert drive_endpoints(repair, good, events)
    for audit in [
        "",
        good + "\n" + good,
        good.replace(" 7", " 9"),
        good.replace(value, "0"),
    ]:
        assert not drive_endpoints(repair, audit, events)


def test_alias_temporal_assignment():
    def read(changes):
        return separate_lamps(
            changes,
            [(1, "SWITCHON", 1, 5), (2, "SWITCHON", 6, 10)],
            2,
            [["switchon", ["light_1"]]],
            {"indices": [1, 2]},
            "selection\t1\ttablelamp\tTrue\nselection\t2\ttablelamp\tTrue",
            "2",
        )

    assert read([(0, False), (0, False), (4, True), (7, True)]) == [
        (0, False),
        (7, True),
    ]
    assert read([(0, False), (0, False), (7, True), (8, True)]) is None


def test_rigid_interpolation():
    a = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1)
    b = (0.01, 0, 0, 0, 1, 0, 0, 1, 1, 1)
    points = [
        r[-1]
        for r in refined_track([(0, None, "pose", a), (1, None, "pose", b)], 0.1, 0.001)
    ]
    assert np.allclose(points[0], a) and np.allclose(points[-1], b)
    assert (
        max(travel(points[i - 1], points[i], 0.1) for i in range(1, len(points)))
        <= 0.001000001
    )
    with pytest.raises(ValueError):
        list(refined_track([], 1, -1))


@pytest.mark.parametrize(
    "field,value",
    [
        ("liner", "unknown"),
        ("accessible", False),
        ("retained", False),
        ("clear", False),
        ("inside", False),
        ("settled", 8),
        ("dynamic", 1),
        ("missing", 1),
        ("drift", 0.01),
    ],
)
def test_occupied_load(field, value):
    t = {
        "liner": "food-bin",
        "accessible": True,
        "retained": True,
        "clear": True,
        "inside": True,
        "settled": 9,
        "dynamic": 0,
        "missing": 0,
        "samples": 10,
        "drift": 0.001,
    }
    assert admissible("milk", "freezer", "putin", t)
    assert not admissible("dish_soap", "freezer", "putin", t)
    t[field] = value
    assert not admissible("milk", "freezer", "putin", t)


def test_freezer_scope():
    track = {
        "shape": "box",
        "external": "bounded",
        "samples": 30,
        "peaks": {},
        "first": None,
        "gap_m": 0.0018,
        "max_step_m": 0.0007,
    }
    t = {
        "endpoint": True,
        "complete": True,
        "avatar_clear": True,
        "trace_bound": True,
        "inventory": 1,
        "tracks": [track] * 14,
        "angle": 50,
        "dynamic": 0,
        "carried": [],
        "mount_records": ["289 PRE_APP_Fridge_01_06 -0.12 1000"],
    }
    row = {
        "rule": SWEEP,
        "action": "open",
        "subject": "freezer_289",
        "destination": None,
        "measurement": t,
    }
    assert evaluate(row)
    t["mount_records"] = []
    assert not evaluate(row)


def test_approach_is_not_an_actuator_endpoint():
    scene = {
        "nodes": [
            {"id": 10, "class_name": "diningchair"},
            {"id": 11, "class_name": "dishwasher"},
        ],
        "edges": [],
    }
    script = [
        "[PULL] <chair> (10)",
        "[TURNTO] <dishwasher> (11)",
        "[OPEN] <dishwasher> (11)",
    ]
    steps, drives, mapping = drive_plan(script, scene)
    assert steps[0] == "[WALK] <chair> (10)"
    repair = {"indices": mapping, "drives": drives}
    events = [["pull", ["chair_10"]], ["turnto", ["washing_machine_11"]]]
    audit = "drive-complete\t0 pull 10\t0.04\ndrive-complete\t1 face 11\t0.2"
    assert drive_endpoints(repair, audit, events)
    assert not drive_endpoints(repair, "", events)
    assert not drive_endpoints(repair, audit.replace("0.2", "6.0"), events)


def test_release_settling_uses_horizontal_drift():
    from domiknows.embodiedAgent.unity.geometry import release_trial

    bullet = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    p = BulletClient(connection_mode=bullet.DIRECT)
    try:
        base = p.createMultiBody(
            0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2, 0.01, 0.2])
        )
        payload = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.02, 0.02, 0.02])
        drift = []
        assert release_trial(
            p, payload, [0, 0.033, 0, 0, 0, 0, 1], base, 0.1, 0.4, drift=drift
        )
        assert drift[0] < 0.002
    finally:
        p.disconnect()
