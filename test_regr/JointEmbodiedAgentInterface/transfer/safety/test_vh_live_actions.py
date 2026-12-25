"""Replay must never count a native prefix as an executed extended command."""

import gzip
import json

import pytest

from domiknows.embodiedAgent.unity.coverage_audit import native_slots
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import drive_endpoints
from domiknows.embodiedAgent.unity.live_actions import (
    bind_actions,
    valid_window,
    verified_actions,
)

SCENE = {
    "nodes": [
        {"id": i, "class_name": name}
        for i, name in enumerate(("cup", "water", "towel"), 1)
    ]
}


def compile_plan(*lines, drives=()):
    return bind_actions(lines, SCENE, drives, range(len(lines)))


def test_pour_keeps_both_objects_and_frees_a_hand_before_close():
    lines = [
        "[GRAB] <cup> (1)",
        "[GRAB] <water> (2)",
        "[POUR] <water> (2) <cup> (1)",
        "[CLOSE] <freezer> (4)",
        "[DRINK] <cup> (1)",
    ]
    native, requests, indices = compile_plan(*lines)
    assert native == lines[:2] + ["[PUTOBJBACK] <water> (2)"] + lines[3:]
    assert requests == ["1 live-POUR:2 2 1"]
    assert indices == [0, 1, 1, 3, 4]


def test_held_object_needs_no_find_and_following_plug_is_remapped():
    native, requests, indices = compile_plan(
        "[GRAB] <cup> (1)",
        "[SCRUB] <cup> (1)",
        "[RINSE] <cup> (1)",
        "[WALK] <keyboard> (5)",
        drives=["3 plug 5"],
    )
    assert native == ["[GRAB] <cup> (1)", "[WALK] <keyboard> (5)"]
    assert requests == ["0 live-SCRUB:1 1", "0 live-RINSE:2 1", "1 plug 5"]
    assert indices == [0, 0, 0, 1]


def test_unheld_uses_native_approach_and_no_duplicate_waypoint():
    native, requests, indices = compile_plan(
        "[GRAB] <water> (2)", "[WASH] <cup> (1)", "[RINSE] <cup> (1)"
    )
    assert native[-1] == "[FIND] <cup> (1)"
    assert indices == [0, 1, 1]
    assert len(requests) == 2


def test_pull_requires_a_drive_in_addition_to_walk():
    assert compile_plan("[PULL] <towel> (3)") == (
        ["[WALK] <towel> (3)"],
        ["0 pull 3"],
        [0],
    )


@pytest.mark.parametrize(
    "line",
    [
        "[POUR] <cup> (1) <cup> (1)",
        "[POUR] <water> (2)",
        "[READ] <novel> (999)",
        "[TYPE] malformed (1)",
        "[SLEEP] <cup> (1)",
    ],
)
def test_invalid_bindings(line):
    with pytest.raises(ValueError):
        compile_plan("[WALK] <cup> (1)", line)


def test_unanchored_or_ambiguous():
    with pytest.raises(ValueError):
        compile_plan("[WASH] <cup> (1)")
    with pytest.raises(ValueError):
        bind_actions([], {"nodes": [{"id": 1}, {"id": 1}]}, [], [])


def test_exact_order_and_identity_required():
    requests = ["0 live-SCRUB:1 1", "0 live-RINSE:2 1"]
    lines = [
        f"{tag}\t{spec}\tend\tcomplete"
        for spec in requests
        for tag in ("live-start", "live-end", "drive-complete")
    ]
    assert verified_actions(requests, lines)
    for wrong in (
        [],
        lines[:-1],
        lines + lines,
        lines[3:] + lines[:3],
        [s.replace("complete", "failed") for s in lines],
        [s.replace(":1 1", ":1 2") for s in lines],
    ):
        assert not verified_actions(requests, wrong)


def test_shared_callback_cannot_serve_as_independent_motion_evidence(tmp_path):
    log = tmp_path / "trace.audit"
    binding = {
        "indices": [0, 1, 1, 2],
        "action_plan": ["[GRAB]", "[WASH]"],
        "drives": ["1 live-WASH:2 1"],
    }
    log.write_text("")
    assert native_slots(binding, log) == set()
    log.write_text(
        "\n".join(
            f"{tag}\t1 live-WASH:2 1\tend\tcomplete"
            for tag in ("live-start", "live-end", "drive-complete")
        )
    )
    assert native_slots(binding, log) == {0, 2}
    for indices in ([0, 1, 1, 1, 2], [0, 2, 1], [-1, 0]):
        with pytest.raises(ValueError):
            native_slots(dict(binding, indices=indices), log)
    with pytest.raises(ValueError):
        native_slots({"indices": [1, 1]}, log)


def test_compaction_never_relabels_a_measurement(tmp_path):
    source = tmp_path / "reconstructed30"
    source.mkdir()
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "plan.json").write_text("{}")
    (source / "plan.graph.gz").write_bytes(gzip.compress(b'{"nodes":[]}'))
    commands = [
        "[OPEN] <door> (1)",
        "[GRAB] <cup> (2)",
        "[WASH] <cup> (2)",
        "[CLOSE] <door> (1)",
    ]
    binding = {
        "action_plan": commands,
        "indices": [0, 1, 1, 2],
        "drives": ["1 live-WASH:2 2"],
        "diagnostic_only": True,
    }
    (source / "plan.repair.json").write_text(json.dumps(binding))
    rows = [
        {"plan": "plan", "index": i, "pending": "True", "command": cmd, "rule": "probe"}
        for i, cmd in enumerate(commands)
    ]
    ops = audit(tmp_path, rows, {"plan": commands})["plan"]["operations"]
    assert [len(ops[str(i)]["sources"]) for i in range(4)] == [1, 0, 0, 0]


def test_native_placement_after_extended_command_requires_exact_window():
    command = "[PUTBACK] <cup> (1.1) <sink> (1.4)"
    plan = [
        "[FIND] <water> (2)",
        "[PUSH] <water> (2)",
        "[PUTBACK] <cup> (1) <sink> (4)",
    ]
    native, drives, indices = compile_plan(*plan)
    proof = {
        "action_plan": plan,
        "native_commands": native,
        "drives": drives,
        "indices": indices,
        "windows": ["1 PUTBACK 50 80"],
        "resumes": ["resume\t1\t85"],
    }
    assert valid_window(proof, 2, 1, command)
    assert not valid_window(proof, 2, 1, command.replace("sink", "table"))
    assert not valid_window(proof, 2, 1, command.replace("1.4", "1.5"))
    for key, value in (
        ("windows", ["1 GRAB 50 80"]),
        ("windows", ["1 PUTBACK 50 50"]),
        ("resumes", []),
        ("indices", [0, 1, 1]),
        ("drives", []),
    ):
        assert not valid_window({**proof, key: value}, 2, 1, command)


def test_pour_receiver_first_events_cannot_reverse_source():
    plan = ["[GRAB] <water> (2)", "[POUR] <water> (2) <cup> (1)", "[DRINK] <cup> (1)"]
    native, drives, indices = compile_plan(*plan)
    binding = {
        "action_plan": plan,
        "native_commands": native,
        "drives": drives,
        "indices": indices,
    }
    events = [["grab", ["water_2"]], ["pour", ["cup_1", "water_2"]]]
    lines = "\n".join(
        f"{tag}\t{drives[0]}\tend\tcomplete"
        for tag in ("live-start", "live-end", "drive-complete")
    )
    assert drive_endpoints(binding, lines, events)
    assert not drive_endpoints(binding, "", events)
    events[1][1].reverse()
    assert not drive_endpoints(binding, lines, events)
