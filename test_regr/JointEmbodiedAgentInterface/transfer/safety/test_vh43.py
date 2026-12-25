"""Receipt and geometry regressions for the calibrated reconstruction."""

import base64
import struct
from copy import deepcopy

import pytest

from domiknows.embodiedAgent.unity import (
    carried_payload,
    load_basket,
    load_search,
)
from domiknows.embodiedAgent.unity import fixture_slots as slots


def test_fit_uses_only_requested_contained_objects():
    reset = {
        "nodes": [
            {"id": i, "class_name": n}
            for i, n in enumerate(
                ["dishwasher", "cupboard", "water_glass", "dish_soap", "plate"]
            )
        ],
        "edges": [
            {"from_id": i, "to_id": j, "relation_type": "INSIDE"}
            for i, j in [(2, 1), (3, 0), (4, 1)]
        ],
    }
    commands = [
        "[OPEN] <cupboard> (1.1)",
        "[GRAB] <water_glass> (1.2)",
        "[OPEN] <dishwasher> (0)",
        "[FIND] <dish_soap> (3)",
    ]
    assert slots.candidates(reset, commands) == "shelf 1 2\ntray 0 3\n"
    assert not slots.candidates(reset, commands[1:2])
    reset["edges"].append(reset["edges"][0])
    with pytest.raises(ValueError):
        slots.candidates(reset, commands)


def test_native_instance_and_order():
    cmd = "[PUTIN] <plate> (2.1002) <dishwasher> (1.1000)"
    native = "[PUTBACK] <plate> (1002) <dishwasher> (1000)"
    assert slots.same_release(cmd, native)
    assert slots.same_release(cmd, native.replace("PUTBACK", "PUTIN"))
    assert not slots.same_release(cmd, native.replace("PUTBACK", "GRAB"))
    assert not slots.same_release(cmd, native.replace("1002", "1001"))
    assert not slots.same_release(cmd, "[PUTBACK] <dishwasher> (1000) <plate> (1002)")
    assert slots.live_prefix(["[PUSH] <faucet> (12)", native])
    assert not slots.live_prefix(["[PUSH] <button> (12)", native])


@pytest.mark.parametrize("allow", [True, False])
def test_coordinated_atomic(monkeypatch, allow):
    dest = "sink_1"
    monkeypatch.setattr(load_search, "identities", lambda r: ("plate", "sink"))
    monkeypatch.setattr(
        load_search, "inventory", lambda *a: (None, {"plate_1": 1, "plate_2": 2})
    )
    monkeypatch.setattr(load_search, "valid", lambda r, s: True)
    monkeypatch.setattr(load_search, "evaluate", lambda r: allow or r["index"] < 3)

    def row(i):
        return {
            "index": i,
            "destination": dest,
            "events": list(range(i)),
            "subject": f"plate_{i}",
            "schedule": {},
            "measurement": {"slot": {"x": 0}, "waypoints": [[0, 0, 0]]},
        }

    scene = {"calibrated_trials": {str(i): row(i) for i in [1, 2]}}
    current = dict(row(3), measurement={"occupants": [1, 2]})
    prior = {(dest, f"plate_{i}"): (i, {"x": 0}) for i in [1, 2]}
    before = deepcopy((scene, prior))

    def run(r, i, held):
        assert len(held) == i - 1
        assert all(m["x"] == j for j, m in held.values())
        return {"slot": {"x": i}, "waypoints": [[i, 0, 0]]}

    hit = load_search.coordinated(scene, current, prior, {i: i for i in [1, 2, 3]}, run)
    if allow:
        assert hit["slot"]["x"] == 3 and current["replanned"] == [1, 2]
        assert prior[dest, "plate_1"][1]["x"] == 1
    else:
        assert not hit and before == (scene, prior)


def test_compact_insert_checks_actual_aperture():
    t = {
        "support_part": load_basket.MODEL,
        "basket": {
            "model": load_basket.MODEL,
            "mount": load_basket.TRAY,
            "walls": 8,
            "radius": 0.25,
            "center": [0, 0, 0],
        },
        "slot": {"bounds": [[-0.1, 0.01, -0.1], [0.1, 0.1, 0.1]]},
    }
    assert load_basket.verified(t)
    t["slot"]["bounds"][1][0] = 0.26
    assert not load_basket.verified(t)


def test_carried_mesh_contains_both_endpoints():
    p = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    client = BulletClient(connection_mode=p.DIRECT)
    try:
        blob = struct.pack(
            "<I12f12i",
            4,
            0,
            0,
            0,
            0.1,
            0,
            0,
            0,
            0.1,
            0,
            0,
            0,
            0.1,
            0,
            1,
            2,
            0,
            1,
            3,
            1,
            2,
            3,
            0,
            2,
            3,
        )
        shape = ["mesh", base64.b64encode(blob).decode()]

        def sample(x):
            return (0, None, "disabled", (x, 0, 0, 0, 0, 0, 1, 1, 1, 1))

        _, receipt = carried_payload.swept_obstacle(
            client, "2", shape, [sample(0)], [sample(0.2)]
        )
        assert receipt["lower"][0] < 0 and receipt["upper"][0] > 0.3
        assert not carried_payload.swept_obstacle(client, "2", shape, [], [sample(0.2)])
    finally:
        client.disconnect()


def test_packed_rack_keeps_membership():
    reset = {
        "nodes": [
            {"id": i, "class_name": n}
            for i, n in enumerate(["dishwasher", "plate", "plate", "plate"])
        ],
        "edges": [
            {"from_id": i, "to_id": 0, "relation_type": "INSIDE"} for i in [1, 2]
        ],
    }
    commands = ["[OPEN] <dishwasher> (0)"] + [
        f"[PUTBACK] <plate> ({i}) <dishwasher> (0)" for i in [1, 2, 3]
    ]
    assert slots.candidates(reset, commands) == "rack 0 1\nrack 0 2\n"
    assert not slots.candidates(reset, commands[:-1])


def test_center_view_bound_to_failed_prefix(tmp_path):
    import json

    from domiknows.embodiedAgent.unity import recovery

    primary = tmp_path / "grip" / "a-op4"
    center = tmp_path / "center" / primary.name
    primary.parent.mkdir()
    center.parent.mkdir()
    row = {"plan": "a", "source": "grip", "index": 4, "prefix": "abc"}
    result = {"key": "a", "submitted": 4, "prefix_only": True, "status": "completed"}
    primary.with_suffix(".json").write_text(
        json.dumps(
            dict(
                result,
                status="unsuccessful",
                message="Post-action visibility unavailable",
            )
        )
    )
    center.with_suffix(".audit").write_text("shelf-visible\tposition\n")
    center.with_suffix(".json").write_text(json.dumps(dict(result, submitted=3)))
    assert recovery.recover(tmp_path, primary, row) == primary
    center.with_suffix(".json").write_text(json.dumps(result))
    assert recovery.recover(tmp_path, primary, row) == center
    assert recovery.verified(row)
    row["source"] = "checkpoint"
    assert not recovery.verified(row)


def test_cupboard_close_reaches_fixture_trials():
    from domiknows.embodiedAgent.unity.validation_profiles import records

    item = {"source": "isolated30", "plan": "x", "index": 6}
    row = {**item, "command": "[CLOSE] <cupboard> (1.229)"}
    assert not list(records(None, {}, [item], [{"plan": "x", "records": [row]}]))


def test_receiver_translation_requires_receipt():
    logical = "[PUTBACK] <plate> (1.1000) <cupboard> (1.229)"
    original = "[PUTBACK] <plate> (1000) <cupboard> (229)"
    actual = original.replace("PUTBACK", "PUTIN")
    proof = [[4, original, 1000, 229]]
    assert slots.same_release(logical, actual, 4, proof)
    assert not slots.same_release(logical, actual, 5, proof)
    assert not slots.same_release(logical, actual, 4, proof * 2)
