"""Navigation helpers preserve the requested command subsequence and object IDs."""

from domiknows.embodiedAgent.unity.fixture_slots import candidates
from domiknows.embodiedAgent.unity.selection_routes import selection_routes


def scene(*classes):
    return {
        "nodes": [{"id": i, "class_name": name} for i, name in enumerate(classes, 1)],
        "edges": [],
    }


def test_spectacles_need_selection_and_observed_containment():
    graph = scene("spectacles", "cupboard")
    commands = ["[OPEN] <cupboard> (2)", "[FIND] <spectacles> (1)"]
    assert candidates(graph, commands, selection=True) == ""
    graph["edges"].append({"from_id": 1, "to_id": 2, "relation_type": "INSIDE"})
    assert candidates(graph, commands, geometry=True) == ""
    assert candidates(graph, commands, selection=True) == "shelf 2 1\n"


def test_cross_room_visits_require_a_unique_local_anchor():
    graph = scene("diningroom", "homeoffice", "cup", "faucet", "faucet")
    for n in graph["nodes"][:2]:
        n["category"] = "Rooms"
    graph["edges"] = [
        {"from_id": i, "to_id": j, "relation_type": "INSIDE"}
        for i, j in [(3, 2), (4, 1)]
    ]
    plan = ["[WALK] <diningroom> (1)", "[WALK] <cup> (3)"]
    assert selection_routes(plan, [], [0, 1], graph) == (
        [plan[0], "[WALK] <faucet> (4)", "[WALK] <homeoffice> (2)", plan[1]],
        [],
        [0, 3],
    )
    graph["edges"].append({"from_id": 5, "to_id": 1, "relation_type": "INSIDE"})
    assert selection_routes(plan, [], [0, 1], graph) == (plan, [], [0, 1])


def test_repeated_grab_returns_same_glass_to_recorded_support():
    grab = "[GRAB] <water_glass> (1)"
    place = "[PUTBACK] <water_glass> (1) <sink> (2)"
    plan = [
        grab,
        place,
        grab,
        "[SWITCHOFF] <faucet> (3)",
        grab,
        "[DRINK] <water_glass> (1)",
    ]
    native, drives, mapping = selection_routes(
        plan, ["5 plug 3"], range(len(plan)), scene("waterglass", "sink", "faucet")
    )
    assert [native[i] for i in mapping] == plan
    assert native[4:6] == [place, grab] and drives == ["6 plug 3"]


def test_reacquisition_does_not_consume_a_reference_grab():
    grab = "[GRAB] <bowl> (1)"
    find = "[FIND] <bowl> (1)"
    commands, drives, indices = selection_routes(
        [grab, find], ["1 live-SCRUB:2 1"], [0, 1, 1], scene("bowl")
    )
    assert commands == [grab, "[PUTOBJBACK] <bowl> (1)", find, grab]
    assert drives == ["3 live-SCRUB:2 1"]
    assert indices == [0, 2, 3]
    original = [find, grab]
    assert selection_routes(
        original, ["0 live-WASH:1 1"], [0, 0, 1], scene("bowl")
    ) == (original, ["0 live-WASH:1 1"], [0, 0, 1])


def test_only_return_a_held_pour_source_before_switching():
    plan = ["[GRAB] <cup> (1)", "[GRAB] <water> (2)", "[SWITCHON] <oven> (3)"]
    graph = scene("cup", "water", "oven")
    assert selection_routes(plan, [], range(3), graph)[0] == plan
    native, drives, indices = selection_routes(
        plan, ["1 live-POUR:2 2 1"], [0, 1, 1, 2], graph
    )
    assert native[2:4] == ["[PUTOBJBACK] <water> (2)", "[FIND] <oven> (3)"]
    assert drives == ["1 live-POUR:2 2 1"] and indices == [0, 1, 1, 4]
