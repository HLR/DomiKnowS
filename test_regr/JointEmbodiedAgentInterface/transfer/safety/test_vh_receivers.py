"""Receiver fixture identity and ordered native predecessor checks."""

from domiknows.embodiedAgent.unity.live_actions import bind_actions
from domiknows.embodiedAgent.unity.selection_routes import (
    interaction_routes,
    keyboard_links,
)


def scene(*names):
    return {
        "nodes": [{"id": i, "class_name": name} for i, name in enumerate(names, 1)],
        "edges": [],
    }


def test_only_mail_proxy_has_flap_and_keeps_actions_in_order():
    commands = [
        "[FIND] <paper> (1)",
        "[OPEN] <paper> (1)",
        "[TYPE] <keyboard> (2)",
        "[CLOSE] <paper> (1)",
    ]
    reset = scene("paper", "keyboard")
    for original in (None, scene("notes", "mail")):
        result, drives, _ = bind_actions(
            commands, reset, [], range(4), original=original
        )
        assert commands[1] in result and commands[3] in result
        assert len(drives) == 1
    native, drives, indices = bind_actions(
        commands, reset, [], range(4), original=scene("mail", "keyboard")
    )
    assert native == [commands[0], "[FIND] <keyboard> (2)", commands[0]]
    assert drives == ["0 live-OPEN:1 1", "1 live-TYPE:2 2", "2 live-CLOSE:3 1"]
    assert indices == [0, 0, 1, 2]


def test_keyboard_needs_one_adjacent_computer_and_explicit_power():
    reset = scene("keyboard", "computer", "computer")
    power = ["[SWITCHON] <computer> (2)"]
    reset["edges"].append({"from_id": 1, "to_id": 2, "relation_type": "CLOSE"})
    assert keyboard_links(reset, power) == ""
    reset["nodes"][0]["states"] = ["PLUGGED_IN"]
    assert keyboard_links(reset, []) == ""
    assert keyboard_links(reset, ["[SWITCHON] <computer> (3)"]) == ""
    assert keyboard_links(reset, power) == "1 2\n"
    reset["edges"].append({"from_id": 1, "to_id": 3, "relation_type": "CLOSE"})
    assert keyboard_links(reset, power) == ""


def test_clear_bowl_only_for_sink_pour_then_restore_grip():
    commands = ["[GRAB] <bowl> (1)", "[GRAB] <soap> (2)"]
    args = commands, ["1 live-POUR:2 2 3"], [0, 1, 1], scene("bowl", "soap", "sink")
    native, drives, indices = interaction_routes(*args, receivers=True)
    assert native == commands + [
        "[PUTOBJBACK] <bowl> (1)",
        "[FIND] <sink> (3)",
        "[FIND] <bowl> (1)",
        commands[0],
    ]
    assert drives == ["3 live-POUR:2 2 3"] and indices == [0, 1, 3]
    assert interaction_routes(*args)[0] == commands + ["[FIND] <sink> (3)"]


def test_seated_turn_requires_standing_before_computer():
    commands = ["[SIT] <chair> (1)", "[TURNTO] <computer> (2)"]
    assert interaction_routes(
        commands, [], [0, 1], scene("chair", "computer"), receivers=True
    ) == ([commands[0], "[STANDUP]", commands[1]], [], [0, 2])


def test_approach_novel_before_grab_and_return_before_placement():
    commands = [
        "[GRAB] <notes> (1)",
        "[SIT] <couch> (2)",
        "[GRAB] <novel> (3)",
        "[PUTBACK] <notes> (1) <novel> (3)",
    ]
    native, drives, indices = interaction_routes(
        commands,
        ["2 live-READ:3 3"],
        [0, 1, 2, 2, 3],
        scene("notes", "couch", "novel"),
        receivers=True,
    )
    assert native == commands[:2] + [
        "[STANDUP]",
        "[FIND] <novel> (3)",
        commands[2],
        "[PUTOBJBACK] <novel> (3)",
        "[FIND] <novel> (3)",
        commands[3],
    ]
    assert drives == ["4 live-READ:3 3"] and indices == [0, 1, 4, 4, 7]
