"""Exercise interaction routing without requiring a licensed Unity installation."""

from domiknows.embodiedAgent.unity.selection_routes import interaction_routes


def route(names, commands, drives, indices):
    scene = {
        "nodes": [{"id": i + 1, "class_name": name} for i, name in enumerate(names)]
    }
    result = interaction_routes(commands, drives, indices, scene)
    ordered = iter(result[0])
    assert all(line in ordered for line in commands)
    return result


def test_keep_native_alias_and_pour_at_stationary_receiver():
    grab = "[GRAB] <water_glass> (1)"
    water = "[GRAB] <water> (2)"
    drive = "1 live-POUR:2 2 1"
    native, drives, indices = route(
        ["waterglass", "water"], [grab, water], [drive], [0, 1, 1]
    )
    assert native == [
        grab,
        water,
        "[PUTOBJBACK] <water_glass> (1)",
        "[FIND] <water_glass> (1)",
        grab,
    ]
    assert drives == ["3 live-POUR:2 2 1"]
    assert indices == [0, 1, 3]


def test_wash_and_rinse_stay_on_the_same_stationary_bowl():
    grab = "[GRAB] <bowl> (1)"
    towel = "[GRAB] <towel> (2)"
    native, drives, indices = route(
        ["bowl", "towel"],
        [grab, towel],
        ["0 live-WASH:1 1", "0 live-RINSE:2 1", "1 live-WIPE:4 1"],
        [0, 0, 0, 1, 1],
    )
    assert native == [
        grab,
        "[PUTOBJBACK] <bowl> (1)",
        "[FIND] <bowl> (1)",
        grab,
        towel,
        "[PUTOBJBACK] <bowl> (1)",
        "[FIND] <bowl> (1)",
        grab,
    ]
    assert indices == [0, 2, 2, 4, 6]
    assert drives == ["2 live-WASH:1 1", "2 live-RINSE:2 1", "6 live-WIPE:4 1"]


def test_grab_before_attachment_and_keep_reference_find():
    grab = "[GRAB] <glasses> (1)"
    find = "[FIND] <glasses> (1)"
    native, drives, indices = route(
        ["glasses"], [grab, find], ["1 live-PUTON:2 1"], [0, 1, 1]
    )
    assert native == [grab, "[PUTOBJBACK] <glasses> (1)", find, grab]
    assert drives == ["3 live-PUTON:2 1"] and indices == [0, 2, 3]


def test_plate_released_before_soaping_and_reacquired_only_for_later_use():
    grab = "[GRAB] <plate> (1)"
    soap = "[GRAB] <soap> (2)"
    put = "[PUTBACK] <soap> (2) <plate> (1)"
    store = "[PUTIN] <plate> (1) <cupboard> (3)"
    for later in ([], [store]):
        native, _, indices = route(
            ["plate", "soap", "cupboard"],
            [grab, soap, put] + later,
            [],
            range(3 + len(later)),
        )
        assert native[:5] == [
            grab,
            soap,
            "[PUTOBJBACK] <plate> (1)",
            "[FIND] <plate> (1)",
            put,
        ]
        assert native[5:] == ([grab, store] if later else [])
        assert [native[i] for i in indices] == [grab, soap, put] + later


def test_do_not_return_unheld_receiver_or_move_other_tools():
    grab = "[GRAB] <bowl> (1)"
    drives = ["0 live-WASH:1 2"]
    assert route(["bowl", "bowl"], [grab], drives, [0, 0]) == ([grab], drives, [0, 0])
