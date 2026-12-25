"""Cross-check physical recovery and the shared calibrated acceptance gates."""

import json
from copy import deepcopy

import pytest

from domiknows.embodiedAgent.unity import bottle, load_basket, load_search, recovery
from domiknows.embodiedAgent.unity.carried_payload import complete
from domiknows.embodiedAgent.unity.fixture_reset import pinned_layout


def test_mount_includes_nested_occupants():
    scene = {
        "nodes": [
            {"class_name": "table", "id": 226},
            {"class_name": "washing_machine", "id": 1001},
        ],
        "edges": [
            {"from_id": a, "to_id": b, "relation_type": "INSIDE"}
            for a, b in [(1001, 201), (77, 1001), (42, 77)]
        ],
    }
    cmd = ["[OPEN] <dishwasher> (1001)"]
    assert pinned_layout(cmd, scene) == [1001, 42, 77]
    assert not pinned_layout(["[GRAB] <item> (77)"], scene)
    scene["edges"][0]["to_id"] = 1
    assert not pinned_layout(cmd, scene)


def test_retry_cannot_replace_success(tmp_path):
    base = tmp_path / "1-op2"
    alternate = tmp_path / "retry" / base.name
    alternate.parent.mkdir()
    ok = {"key": "1", "status": "completed", "prefix_only": True, "submitted": 2}
    for path in (base, alternate):
        path.with_suffix(".json").write_text(json.dumps(ok))
    row = {"plan": "1", "prefix": "abc", "index": 2, "source": "grip"}
    alternate.with_suffix(".audit").write_text("view-retry\t1\n")
    assert recovery.recover(tmp_path, base, row) == base
    base.with_suffix(".json").write_text(json.dumps(dict(ok, status="unsuccessful")))
    assert recovery.recover(tmp_path, base, row) == alternate
    assert recovery.verified(row)
    assert not recovery.verified(dict(row, index=1))
    assert not recovery.verified(dict(row, source="reconstructed30"))


def test_locked_second_grasp():
    row = {
        "events": [["grab", ["fork_2"]], ["grab", ["fork_3"]]],
        "subject": "fork_2",
        "source": "checkpoint",
        "checkpoint": {"other_grasps": ["3"]},
    }
    e = {
        "owner": "3",
        "samples": 2,
        "mode": "locked",
        "step": 0,
        "padding": 0.1,
        "lower": [0] * 3,
        "upper": [1] * 3,
    }
    assert complete(row, {"held_envelopes": [e]})
    for bad in (dict(e, step=0.1), dict(e, padding=0.02), dict(e, owner="2")):
        assert not complete(row, {"held_envelopes": [bad]})
    assert not complete(dict(row, source="extra"), {"held_envelopes": [e]})


def test_bottle_requires_sealed_article():
    row = {"action": "putback", "events": [], "subject": "dish_soap_10"}
    m = {
        "bottle_model": bottle.MODEL,
        "mass_trials": 27,
        "support_part": "Sink",
        "walls": [1, 2, 3, 4],
        "welded_grid": True,
        "slot": {
            "bounds": [[0, 0, 0], [0.1, 0.3, 0.1]],
            "pose": [[0, 0, 0], [0, 0, 0, 1]],
        },
    }
    assert bottle.verified(row, m)
    assert not bottle.verified(dict(row, events=[["open", ["dish_soap_10"]]]), m)
    assert not bottle.verified(row, dict(m, mass_trials=9))
    assert not bottle.verified(row, dict(m, walls=[1] * 4))
    assert not bottle.article(("dish_soap", "plate"), "putback", [], "dish_soap_10")


def test_basket_geometry_and_material():
    m = {
        "support_part": load_basket.MODEL,
        "basket": {
            "model": load_basket.MODEL,
            "mount": load_basket.TRAY,
            "walls": 8,
            "radius": 0.327,
            "center": [0, 0, 0],
        },
        "slot": {"bounds": [[-0.12, 0.004, -0.18], [0.12, 0.11, 0.18]]},
    }
    assert load_basket.verified(m)
    m["slot"]["bounds"][1] = [0.3, 0.15, 0.3]
    assert not load_basket.verified(m)
    with pytest.raises(ValueError, match="material"):
        load_basket.identify(
            ("clothes_pants", "washing_machine"),
            "1",
            "2",
            (
                {1: ["1", "", "Napkin", 0, "False"]},
                {1: [0, "Napkin_2", 0, 0, "box"]},
                {},
            ),
        )


def test_backtracking_is_transactional(monkeypatch):
    subject = "cup_3"
    dest = "sink_4"
    a = {
        "index": 1,
        "subject": subject,
        "destination": dest,
        "measurement": {"waypoints": [[0, 0, 0]], "slot": {"id": 1}},
        "events": [["grab", [subject]]],
        "schedule": {},
    }
    b = {
        "index": 2,
        "subject": "plate_5",
        "destination": dest,
        "events": a["events"] + [["putback", [dest, subject]]],
        "measurement": {"occupants": ["3"]},
    }
    scene = {"calibrated_trials": {"1": a}}
    prior = {(dest, subject): (1, a["measurement"]["slot"])}
    original = deepcopy(scene)
    monkeypatch.setattr(load_search, "valid", lambda r, s: True)
    monkeypatch.setattr(load_search, "evaluate", lambda r: True)

    def run(r, item, occ):
        if item == 1:
            return {"waypoints": [[0.4, 0, 0]], "slot": {"id": 2}}
        assert occ[dest, subject][1]["id"] == 2
        return None

    assert not load_search.alternate(scene, b, prior, {1: 1, 2: 2}, run)
    assert scene == original and prior[dest, subject][1]["id"] == 1
    assert load_search.alternate(
        scene,
        b,
        prior,
        {1: 1, 2: 2},
        lambda r, item, occ: run(r, item, occ) if item == 1 else {"slot": {"id": 3}},
    )
    assert prior[dest, subject][1]["id"] == 2


def test_locked_envelope_uses_actual_samples():
    p = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    client = BulletClient(connection_mode=p.DIRECT)
    try:
        box = ["box", "(0,0,0)", "(.1,.2,.1)"]
        pose = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1)
        history = [(i, None, "disabled", pose) for i in [3, 4]]
        assert recovery.hold(client, "3", box, history)[1]["padding"] == 0.1
        assert recovery.hold(client, "3", box, history[:1]) is None
        history[1] = (4, None, "disabled", (0.02, *pose[1:]))
        assert recovery.hold(client, "3", box, history) is None
    finally:
        client.disconnect()


def test_mounted_prefix():
    row = {
        "source": "appliance30",
        "action": "open",
        "plan": "1",
        "index": 2,
        "subject": "dishwasher_13",
        "trace": "trace",
        "audit": "audit",
        "events": [["walk", ["dining_room_201"]], ["find", ["dishwasher_13"]]],
        "command": "[OPEN] <dishwasher> (1.13)",
    }
    repair = {
        "adaptive": True,
        "indices": [0, 1, 2],
        "layout": [13, 14],
        "native_commands": [
            "[WALK] <diningroom> (201)",
            "[FIND] <dishwasher> (13)",
            "[OPEN] <dishwasher> (13)",
        ],
    }
    result = {"prefix_only": True, "status": "completed", "key": "1", "submitted": 3}
    audit = "fixture-placement\tstart\tfinish"
    receipt = recovery.mounted_prefix(row, repair, audit, result)
    assert recovery.check_mount(row, receipt)
    assert not recovery.mounted_prefix(
        row, dict(repair, indices=[0, 2, 3]), audit, result
    )
    assert not recovery.mounted_prefix(row, dict(repair, removed=[13]), audit, result)
    assert not recovery.mounted_prefix(row, repair, audit + "\nfixture-absent", result)
    assert not recovery.mounted_prefix(row, repair, audit, dict(result, submitted=2))
    assert not recovery.check_mount(dict(row, trace="wrong"), receipt)
    assert not recovery.check_mount(row, dict(receipt, layout=[14, 13]))
    repair["native_commands"][1] = "[FIND] <dishwasher> (14)"
    assert not recovery.mounted_prefix(row, repair, audit, result)
