"""Calibrated-only loading and sweep counterexamples."""

import pytest

from domiknows.embodiedAgent.unity.fixture_trials import synchronized
from domiknows.embodiedAgent.unity.loading import clear_path, compound, restore
from domiknows.embodiedAgent.unity.payload_trials import (
    admissible,
    bound_load,
    inventory,
)


def pose(x=0, y=0):
    return [x, y, 0, 0, 0, 0, 1, 1, 1, 1]


def test_common_clock():
    tracks = list(
        synchronized(
            {0: pose(), 1: pose(0.1)},
            [(1, {0: pose(0.05), 1: pose(0.15)})],
            {0: 0.2, 1: 0.3},
        )
    )
    assert len(tracks) >= 11
    for _, frame in tracks[1:]:
        assert frame[1][0] - frame[0][0] == pytest.approx(0.1)
    bad = pose()
    bad[7] = 2
    with pytest.raises(ValueError):
        list(synchronized({0: pose()}, [(1, {0: bad})], {0: 0.1}))


def test_inventory():
    row = {
        "destination": "dishwasher_22",
        "events": [
            ["open", ["dishwasher_22"]],
            ["putback", ["dishwasher_22", "plate_10"]],
        ],
    }
    assert inventory(row, "dishwasher") == (True, {"plate_10": 1})
    row["events"] += [["grab", ["plate_10"]], ["close", ["dishwasher_22"]]]
    assert inventory(row, "dishwasher") == (False, {})


@pytest.mark.parametrize(
    "source,dest,ok",
    [
        ("cup", "sink", True),
        ("mouse", "mousepad", True),
        ("dish_soap", "dishwasher", False),
        ("soap", "washing_machine", False),
        ("plate", "table", True),
        ("fork", "desk", False),
    ],
)
def test_receivers(source, dest, ok):
    from domiknows.embodiedAgent.unity.payload_trials import LINERS

    r = {
        "liner": LINERS[dest][0],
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
    assert admissible(source, dest, "putback", r) == ok
    assert not admissible(source, dest, "pour", r)


def test_route_binding():
    row = {"destination": "table_2", "events": []}
    slot = {
        "floor": [[-1, -1, -1], [1, 0, 1]],
        "bounds": [[-0.1, 0, -0.1], [0.1, 0.2, 0.1]],
        "pose": [pose(0, 0.1)[:3], pose()[3:7]],
    }
    r = {
        "occupants": [],
        "route": "slot",
        "extension_deg": 0,
        "waypoints": [pose(0, 0.3)[:7], pose(0, 0.104)[:7]],
        "slot": slot,
    }
    assert bound_load(row, r)
    assert not bound_load(row, dict(r, extension_deg=15))
    assert not bound_load(row, dict(r, waypoints=[[float("nan")] * 7] * 2))
    row.update(events=[["putback", ["table_2", "plate_1"]]], reset="a")
    assert not bound_load(row, r)
    r["occupants"] = ["1"]
    prior = {
        "subject": "plate_1",
        "destination": "table_2",
        "reset": "a",
        "events": [],
        "measurement": {"slot": slot},
    }
    assert not bound_load(row, r, {"calibrated_trials": {"0": prior}})


@pytest.fixture
def bullet():
    p = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    client = BulletClient(connection_mode=p.DIRECT)
    try:
        yield client
    finally:
        client.disconnect()


def test_terminal_contact_does_not_authorize_approach_collision(bullet):
    p = bullet
    cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05] * 3)
    b = p.createMultiBody(0, cube)
    floor = p.createMultiBody(0, cube, basePosition=[0, -0.05, 0])
    path = [pose(0, 0.15), pose(0, 0.051)]
    assert clear_path(p, b, {floor: "floor"}, 0.1, path, floor, {})
    assert not clear_path(p, b, {floor: "floor"}, 0.1, path, -1, {})
    assert not clear_path(
        p, b, {floor: "floor"}, 0.1, [pose(0, 0.04)] + path, floor, {}
    )
    assert not restore(p, {"10": {}}, {}, {}, [])


def test_rigid_compound(bullet):
    p = bullet
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05] * 3)
    bodies = {
        j: (p.createMultiBody(0, shape), pose(0.1 * j), 0.1, "box") for j in (0, 1)
    }
    shapes = {j: [None] * 5 + ["(0,0,0)", "(.1,.1,.1)"] for j in bodies}
    tracks = {j: [(0, None, "tick", pose(0.1 * j + 0.25))] for j in bodies}
    tracks[1][0][-1][0] += 0.01
    with pytest.raises(ValueError):
        compound(p, tracks, bodies, shapes)
    tracks[1][0][-1][0] -= 0.01
    root, _, _ = compound(p, tracks, bodies, shapes)
    assert len(bodies) == 1
    assert p.getAABB(bodies[root][0])[1][0] == pytest.approx(0.15)


def test_seam_requires_constant_depth_and_vertical_normal():
    from domiknows.embodiedAgent.unity.loading import panel_seam

    parts = [["9", "freezer", "Collider"]] * 2
    shapes = [
        [None, "MOD_APP_Fridge_door_0" + i, None, None, "box"] for i in ("1", "2")
    ]

    def check(normal=(0, 1, 0), distance=-0.00027, owner=9):
        return panel_seam(
            parts, shapes, 0, 1, owner, [[None] * 7 + [normal, distance]], -0.00027
        )

    assert check()
    assert not check(distance=-0.00032)
    assert not check(normal=(1, 0, 0))
    assert not check(owner=8)
    shapes[1][1] = "wall"
    assert not check()


def test_freezer_roof_is_not_a_shelf():
    row = {"destination": "freezer_289", "events": [["open", ["freezer_289"]]]}
    r = {
        "support_part": "Collider 7",
        "occupants": [],
        "route": "around",
        "extension_deg": 15,
        "hinge_samples": 638,
        "panel_depths": [-0.00027],
        "waypoints": [pose(0, 0.3)[:7], pose(0, 0.104)[:7]],
        "slot": {
            "floor": [[-1, -1, -1], [1, 0, 1]],
            "bounds": [[-0.1, 0, -0.1], [0.1, 0.2, 0.1]],
            "pose": [pose(0, 0.1)[:3], pose()[3:7]],
        },
    }
    assert bound_load(row, r)
    assert not bound_load(row, dict(r, support_part="Collider 3"))
    assert not bound_load(row, dict(r, hinge_samples=1))
    assert not bound_load(row, dict(r, panel_depths=[-0.003]))
    assert not bound_load(dict(row, events=[]), r)
