"""Calibrated scene evidence must stay bound to the receiver and trajectory."""

import json

import pytest

from domiknows.embodiedAgent.unity import appliance_bindings as ab
from domiknows.embodiedAgent.unity import carried_payload as cp
from domiknows.embodiedAgent.unity.coverage_audit import candidates
from domiknows.embodiedAgent.unity.fixture_reset import receiver_commands
from domiknows.embodiedAgent.unity.geometry import release_trial
from domiknows.embodiedAgent.unity.loading import restore
from domiknows.embodiedAgent.unity.payload_trials import admissible, bound_load


def test_observed_stance():
    line = "stance-observed\t3\tOPEN\t(0,.95,0)\t(.1,.1,0)\t(-.1,.1,0)"
    assert ab.valid_stance(ab.observed_stance(line, 3, "OPEN"))
    for bad in (
        line.replace(".95", "nan"),
        line + "\n" + line,
        line.replace("OPEN", "CLOSE"),
        line.replace(".95", ".01"),
    ):
        assert not ab.valid_stance(ab.observed_stance(bad, 3, "OPEN"))


def test_receivers_preserve_original():
    nodes = [
        {"id": 1, "class_name": "plate"},
        {"id": 2, "class_name": "cupboard", "properties": ["CONTAINERS"]},
    ]
    cmd = "[PUTBACK] <plate> (1) <cupboard> (2)"
    original = [cmd]
    changed, receipts = receiver_commands(original, {"nodes": nodes})
    assert changed == [cmd.replace("PUTBACK", "PUTIN")]
    assert receipts == [[0, cmd, 1, 2]] and original == [cmd]
    nodes[1]["properties"] = []
    assert receiver_commands(original, {"nodes": nodes}) == (original, [])


@pytest.mark.parametrize(
    "pair,article,component",
    [
        (("dish_soap", "dishwasher"), "DishwasherDetergent_1", "DetergentDispenser"),
        (("coffee_filter", "coffe_maker"), "CoffeeFilter", "FilterBasket"),
        (("clothes_pants", "washing_machine"), "Clothes_pants_1", "Drum"),
        (
            ("laundry_detergent", "washing_machine"),
            "LaundryDetergent",
            "DetergentDrawer",
        ),
    ],
)
def test_proxy_is_not_a_functional_component(pair, article, component):
    parts = {
        1: ["1", "", "Collider", None, "False"],
        2: ["2", "", "Collider", None, "False"],
    }
    shapes = {
        1: [None, "Napkin_1", None, None, "box"],
        2: [None, "MOD_APP_Dishwasher_tray_02", None, None, "box"],
    }

    def check():
        return ab.component_evidence(pair, "1", "2", (parts, shapes, {}))

    with pytest.raises(ValueError, match="component"):
        check()
    shapes[2][1] = component
    with pytest.raises(ValueError, match="material"):
        check()
    shapes[1][1] = article
    assert check()["component"] == component.lower()
    parts[2][4] = "True"
    with pytest.raises(ValueError):
        check()


def test_extra_trajectory(tmp_path):
    base = tmp_path / "extra"
    base.mkdir()
    trace = base / "p-op2.tsv.gz"
    trace.touch()
    record = {
        "key": "p",
        "prefix_only": True,
        "diagnostic_only": True,
        "submitted": 3,
        "status": "completed",
    }

    def find():
        (base / "p-op2.json").write_text(json.dumps(record))
        return list(candidates(tmp_path, "p", 2, "[OPEN] <cupboard> (2)", "fixtures"))

    assert find() == [("extra", trace)]
    record["status"] = "unsuccessful"
    assert not find()
    record.update(status="completed", submitted=2)
    with pytest.raises(ValueError):
        find()


def test_second_grasp():
    row = {"subject": "fork_7", "events": [["grab", ["fork_7"]], ["grab", ["fork_8"]]]}
    assert not cp.complete(row, {})
    e = {
        "owner": "8",
        "samples": 4,
        "lower": [0, 0, 0],
        "upper": [1, 1, 1],
        "step": 0.1,
    }
    t = {"held_envelopes": [e]}
    assert cp.complete(row, t)
    for key, value in (
        ("owner", "9"),
        ("step", float("nan")),
        ("samples", 1),
        ("upper", [0, 0, 0]),
    ):
        assert not cp.complete(row, {"held_envelopes": [dict(e, **{key: value})]})
    row["events"].append(["putback", ["table_1", "fork_8"]])
    assert cp.complete(row, {}) and not cp.complete(row, t)


def test_lift_binding():
    slot = {
        "floor": [[-1, -1, -1], [1, 0, 1]],
        "bounds": [[-0.1, 0, -0.1], [0.1, 0.2, 0.1]],
        "pose": [[0, 0.1, 0], [0, 0, 0, 1]],
    }
    row = {"subject": "plate_1", "destination": "table_2", "events": []}
    t = {
        "occupants": [],
        "route": "lift",
        "extension_deg": 0,
        "waypoints": [[0, 0.1, 0, 0, 0, 0, 1]] * 5,
        "slot": slot,
    }
    assert bound_load(row, t)
    assert not bound_load(row, dict(t, waypoints=t["waypoints"][:-1]))
    assert not bound_load(row, dict(t, route="rack"))
    assert not admissible(
        "dish_soap", "dishwasher", "putback", {"liner": "padded-rack"}
    )


@pytest.fixture
def world():
    mod = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    p = BulletClient(connection_mode=mod.DIRECT)
    try:
        yield p
    finally:
        p.disconnect()


def test_moving_box_envelope(world):
    def frame(x):
        return (0, None, "disabled", [x, 0, 0, 0, 0, 0, 1, 1, 1, 1])

    fields = ["box", "(0,0,0)", "(.1,.1,.1)"]
    _, r = cp.swept_obstacle(world, "8", fields, [frame(0)], [frame(0.3), frame(0.2)])
    assert r["lower"][0] < -0.05 and r["upper"][0] > 0.35
    assert (
        cp.swept_obstacle(
            world, "8", fields, [frame(0)], [(1, None, "pose", frame(0)[-1])]
        )
        is None
    )


def test_real_support_distance(world):
    p = world
    support = p.createMultiBody(
        0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 0.01, 1])
    )
    vertices = [
        [x, y, z] for x in (-0.05, 0.05) for y in (-0.01, 0.01) for z in (-0.05, 0.05)
    ]
    hull = p.createCollisionShape(p.GEOM_MESH, vertices=vertices)
    slots = []
    assert release_trial(
        p,
        hull,
        [0, 0.025, 0, 0, 0, 0, 1],
        support,
        0.1,
        0.4,
        bounds=([-1, 0.01, -1], [1, 1, 1]),
        convex_support=True,
        settled=slots,
    )
    assert abs(slots[0]["bounds"][0][1] - 0.01) < 0.001
    assert not release_trial(
        p,
        hull,
        [0, 0.025, 0, 0, 0, 0, 1],
        support,
        0.1,
        0.4,
        bounds=([-1, 0.05, -1], [1, 1, 1]),
        convex_support=True,
    )


def test_restore_all_before_collision_test(world):
    p = world
    floor = p.createMultiBody(
        0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 0.01, 1])
    )
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05] * 3)
    a, b = [p.createMultiBody(0, shape, basePosition=[0.2, 0.06, 0]) for _ in range(2)]
    f = p.getAABB(floor)
    slots = {
        str(j): {
            "pose": [[x, 0.06, 0], [0, 0, 0, 1]],
            "bounds": [[x - 0.05, 0.01, -0.05], [x + 0.05, 0.11, 0.05]],
            "floor": f,
        }
        for j, x in enumerate((0.2, -0.2))
    }
    args = ({0: ["0"], 1: ["1"]}, {0: (a,), 1: (b,)}, [(floor, *f)])
    assert restore(p, slots, *args)
    assert not restore(p, {"0": slots["0"], "1": slots["0"]}, *args)
