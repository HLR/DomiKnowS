"""Regression cases for modified Unity fixtures and original operation identity."""

from copy import deepcopy

from domiknows.embodiedAgent.unity.fixture_reset import (
    laundry_reset,
    prepare,
    restore_pot,
    translate,
)
from domiknows.embodiedAgent.unity.qualification import qualify


def edge(a, b, rel="INSIDE"):
    return {"from_id": a, "to_id": b, "relation_type": rel}


def scene(names, edges):
    return {
        "nodes": [{"id": i, "class_name": name} for i, name in names.items()],
        "edges": edges,
    }


def test_dishwasher_requires_prior_pickup_and_conflicting_external_support():
    source = scene(
        {1000: "dishwasher", 1001: "plate", 1002: "pot", 226: "table"},
        [
            edge(1000, 201),
            edge(1001, 201),
            edge(1001, 1000),
            edge(1001, 226, "ON"),
            edge(1002, 1000),
        ],
    )
    original = deepcopy(source)
    script = [
        "[OPEN] <dishwasher> (1.1000)",
        "[GRAB] <plate> (1.1001)",
        "[PUTBACK] <plate> (1.1001) <dishwasher> (1.1000)",
    ]
    reset, repair = prepare(source, script)
    assert source == original
    assert repair["layout"] == [1000, 1002]
    assert edge(1001, 1000) not in reset["edges"]
    assert edge(1001, 226, "ON") in reset["edges"]
    assert prepare(source, script[::2])[0] == original
    assert qualify(repair, {"installation": "legacy"}) is None


def test_pot_preserves_device_and_logical_index():
    src = scene({290: "coffe_maker"}, [])
    script = [
        "[OPEN] <coffe_maker> (1.290)",
        "[SWITCHON] <coffe_maker> (1.290)",
        "[CLOSE] <coffe_maker> (1.290)",
    ]
    assert translate(script, False) == (script, [0, 1, 2])
    reset = scene({290: "coffemaker", 291: "coffeepot"}, [edge(291, 201)])
    pot = reset["nodes"][1]
    pot.update(prefab_name="MOD_PRO_Coffeemaker_01_Pot_01", properties=["CAN_OPEN"])
    assert not restore_pot(src, reset)
    reset["nodes"][0].update(prefab_name="PRE_APP_Coffeemaker_01")
    assert restore_pot(src, reset) and restore_pot(src, reset)
    assert len(src["nodes"]) == 2 and len(src["edges"]) == 1
    native, indices = translate(script, True)
    assert indices == [1, 2, 4]
    assert native[indices[0]] == "[OPEN] <coffeepot> (291)"
    assert native[indices[1]] == script[1]
    assert native[indices[2]] == "[CLOSE] <coffeepot> (291)"


def test_laundry_fallback_preserves_room_and_logs_displaced_edge():
    src = scene(
        {1001: "napkin", 1000: "washing_machine", 41: "bathroom_counter"},
        [edge(1001, 1000), edge(1001, 1), edge(1000, 1), edge(41, 1)],
    )
    reps = {1001: {"original": "clothes_pants", "proxy": "napkin"}}
    line = "[PUTBACK] <napkin> (1.1001) <washing_machine> (1.1000)"
    repaired, _, _, log = laundry_reset(src, line, reps, {})
    assert log == [["remove_inside", 1001, 1000], ["add", 1001, 41]]
    assert (
        edge(1001, 41, "ON") in repaired["edges"] and edge(1001, 1) in repaired["edges"]
    )
    assert edge(1001, 1000) in src["edges"]
    assert laundry_reset(src, "", reps, {})[0] == src


def test_static_world_envelope_rejects_malformed_bounds():
    from domiknows.embodiedAgent.unity.scan import static_envelope

    for bounds in (None, (0,) * 6, (1, 0, 0, 0, 1, 1), (0, 0, 0, float("nan"), 1, 1)):
        assert static_envelope(bounds) is None
    center, half = static_envelope((-2, 0, 4, 0, 1, 4))
    assert tuple(center) == (-1, 0.5, 4)
    assert half[0] > 1 and half[1] > 0.5 and half[2] > 0
