"""Cross-check native and calibrated observation bindings."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from domiknows.embodiedAgent.unity import appliance_assay as assay
from domiknows.embodiedAgent.unity import (
    articulation,
    clearance,
    live_actions,
)
from domiknows.embodiedAgent.unity import assembly_evidence as fixtures


def test_disjoint_approach_and_release():
    assert live_actions.native_window(
        ["10 WALK 444 575", "10 PUTBACK 576 622"], 10, "PUTBACK"
    )
    for marker in (
        "10 WALK 440 576",
        "9 WALK 440 570",
        "10 GRAB 440 570",
        "10 PUTBACK 440 570",
        "10 WALK 580 600",
    ):
        assert not live_actions.native_window(
            [marker, "10 PUTBACK 576 622"], 10, "PUTBACK"
        )
    assert not live_actions.native_window([], 10, "PUTBACK")


def test_actual_step_only():
    fields = ["clearance-step", "5", "1001", "3", "(0,0,0)", "(.06,0,.03)"]
    assert clearance.measured_step(fields, "leftstep")
    assert not clearance.measured_step(fields, "rightstep")
    for point in ["(0,0,0)", "(1,0,0)", "(nan,0,0)", "(0,.09,0)", "(0,0)"]:
        assert not clearance.measured_step(fields[:-1] + [point], "leftstep")


def test_conflicting_surface_only_blocks_matching_reset():
    command = "[OPEN] <toilet> (1.37)"
    op = {"command": command}
    output = {"a": {"operations": {"3": op}}}
    row = {
        "source": "detail",
        "audit": "a",
        "plan": "a",
        "index": 3,
        "command": command,
        "diagnostic_only": True,
        "owner": 37,
        "reset": "scene",
        "native": "[OPEN] <toilet> (37)",
        "surface": {
            "owner": 37,
            "audit": "a",
            "samples": [[1, 0, 0], [2, 1, 1]],
            "crossing_frames": 1,
            "clearance_bounded": False,
        },
    }
    fixtures.attach(output, [row])
    assert fixtures.sweep_conflict(op, "scene")
    assert not fixtures.sweep_conflict(op, "other")
    with pytest.raises(ValueError):
        fixtures.attach(output, [dict(row, owner=38)])
    with pytest.raises(ValueError):
        fixtures.attach(
            output, [dict(row, surface=dict(row["surface"], crossing_frames=0))]
        )


def test_hardware_owner_and_verb():
    cmd = "[OPEN] <coffe_maker> (1.290)"
    assert fixtures.motion_identity(cmd, "[OPEN] <coffemaker> (290)")
    for alt in [
        "[CLOSE] <coffemaker> (290)",
        "[OPEN] <coffeepot> (291)",
        "[OPEN] <coffemaker> (291)",
        "[OPEN] <coffeepot> (290)",
    ]:
        assert not fixtures.motion_identity(cmd, alt)


def test_envelope_flap_and_housing():
    row = {"subject": "mail_12", "action": "open"}
    proof = {
        "owner": "12",
        "fixture": "mail",
        "housing": [1],
        "parts": [2],
        "slides": [],
        "labels": ["envelopeflap"],
    }
    tracks = [{"part": 2}]
    assert articulation.verified(row, proof, tracks)
    assert not articulation.verified(row, dict(proof, labels=["paper"]), tracks)
    assert not articulation.verified(row, dict(proof, housing=[2]), tracks)
    assert not articulation.verified(
        dict(row, action="close", events=[]), proof, tracks
    )


def test_dosing_requires_stable_mass_accounting():
    samples = [[4, 20, 0, 0], [5, 18, 2, 0], [6, 15, 5, 0], [7, 15, 5, 0]]
    assert assay.balanced(samples, 5, 0.01)
    assert not assay.balanced(samples, 4, 0.01)
    for i, j, value in [
        (0, 1, 21),
        (1, 0, 9),
        (1, 3, 0.1),
        (2, 2, float("nan")),
        (3, 1, 0),
    ]:
        other = deepcopy(samples)
        other[i][j] = value
        assert not assay.balanced(other, 5, 0.01)


def test_mass_trace_must_match_native_operation_and_grade():
    pair = ("dish_soap", "dishwasher")
    reading = {
        "component": "detergentdispenser",
        "grade": "dishwasherdetergent",
        "product": "dish_soap_1",
        "receiver": "dishwasher_2",
        "index": 3,
        "reset": "scene",
        "samples": [[11, 20, 0, 0], [12, 15, 5, 0], [13, 15, 5, 0]],
        "capacity_g": 7,
        "resolution_g": 0.01,
        "walls": [3, 4],
    }
    raw = ("appliance-mass\t4\t" + json.dumps(reading)).encode()
    row = {
        "subject": reading["product"],
        "destination": reading["receiver"],
        "index": 3,
        "reset": "scene",
        "audit": sha256(raw).hexdigest(),
        "trace": "motion",
        "component": {"walls": [3, 4]},
    }
    assay.bind(row, pair, raw, 4)
    assert assay.verified(row, pair)
    for name, value in [
        ("grade", "dishsoap"),
        ("walls", [4, 5]),
        ("receiver", "dishwasher_3"),
        ("product", "dish_soap_3"),
        ("reset", "other"),
        ("trace", "other"),
    ]:
        assert not assay.verified(
            dict(row, assay=dict(row["assay"], **{name: value})), pair
        )
    with pytest.raises(ValueError):
        assay.bind(row, pair, raw, 3)
    with pytest.raises(ValueError):
        assay.bind(row, pair, raw, None)


def test_turn_bound_to_recorded_hand_path():
    row = {
        "source": "counterturn",
        "index": 2,
        "subject": "plate_9",
        "events": [["grab", ["plate_9"]], ["open", ["dishwasher_4"]]],
    }
    proof = {
        "receipt": ["carry-turn", "2", "9", "8", "(0,0,0)", "(.1,0,0)"],
        "grab": 0,
        "turn": [[i, min(0.01 * i, 0.1), 0, 0] for i in range(12)],
    }
    assert clearance.measured_turn(row, proof)
    assert not clearance.measured_turn(dict(row, source="clockwise"), proof)
    assert not clearance.measured_turn(dict(row, subject="plate_8"), proof)
    for n, value in [(0, 0.02), (5, 0.29), (11, 0.08)]:
        other = deepcopy(proof)
        other["turn"][n][1] = value
        assert not clearance.measured_turn(row, other)
    other = deepcopy(proof)
    other["turn"][4][0] += 1
    assert not clearance.measured_turn(row, other)
    assert not clearance.measured_turn(
        dict(row, events=[row["events"][0], ["drop", ["plate_9"]]]), proof
    )


def test_metered_stream_cannot_miss_or_move_up():
    from domiknows.embodiedAgent.unity.metered_release import parcel_paths

    line = "parcel-hit\t5\t(1,0.2,3)\t(1,0.1,3)"
    assert parcel_paths([line] * 11, 5)
    assert not parcel_paths([line] * 10, 5)
    assert not parcel_paths([line] * 11, 6)
    for impact in ("(1,0.21,3)", "(1.01,0.1,3)", "(nan,0.1,3)", "missing"):
        assert not parcel_paths([line] * 10 + [line.replace("(1,0.1,3)", impact)], 5)


def test_wide_turn_needs_all_twenty_steps():
    row = {
        "source": "wideturn",
        "index": 1,
        "subject": "plate_3",
        "events": [["grab", ["plate_3"]]],
    }
    proof = {
        "receipt": ["carry-turn", "1", "3", "9", "(0,0,0)", "(.2,0,0)"],
        "grab": 0,
        "turn": [[i, min(i * 0.01, 0.2), 0, 0] for i in range(22)],
    }
    assert clearance.measured_turn(row, proof)
    assert not clearance.measured_turn(row, dict(proof, turn=proof["turn"][10:]))


def test_navigation_repair_keeps_original_grasp_and_release():
    from domiknows.embodiedAgent.unity.selection_evidence import same_operations

    events = [["grab", ["plate_2"]], ["putback", ["table_7", "plate_2"]]]
    commands = [
        "[GRAB] <plate> (2)",
        "[WALK] <table> (7)",
        "[PUTBACK] <plate> (2) <table> (7)",
    ]
    assert same_operations(events, commands, [0, 2])
    for extra in ("[PUTOBJBACK] <plate> (2)", "[GRAB] <plate> (3)"):
        assert not same_operations(events, [commands[0], extra, commands[2]], [0, 2])
    assert not same_operations(events, ["[GRAB] <plate> (3)", *commands[1:]], [0, 2])
    assert not same_operations(events, commands, [2, 0])


def test_basin_retries_only_obstructed_routes(tmp_path, monkeypatch):
    from domiknows.embodiedAgent.unity import basin_reach

    row = {
        "subject": "dish_soap_1001",
        "destination": "sink_231",
        "plan": "example",
        "index": 8,
        "measurement": {"blocker": "obstructed grasp"},
    }
    attempts = []

    def approach(client, base, *args):
        attempts.append(base.parent.name)
        return base if base.parent.name == "basin2" else None

    monkeypatch.setattr(basin_reach, "try_approach", approach)
    result = basin_reach.retry(None, tmp_path, {}, row, {}, [], None)
    assert result == tmp_path / "basin2" / "example-op8"
    assert attempts == ["basin", "basin1", "basin2"]
    row["measurement"]["blocker"] = "missing walls"
    assert basin_reach.retry(None, tmp_path, {}, row, {}, [], None) is None
    assert len(attempts) == 3
