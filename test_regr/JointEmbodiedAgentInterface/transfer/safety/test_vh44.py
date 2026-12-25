"""Cross-check reconstructed controller and receiver evidence."""

from copy import deepcopy

import pytest

from domiknows.embodiedAgent.unity import appliance_bindings as ab
from domiknows.embodiedAgent.unity import (
    articulation,
    load_search,
)
from domiknows.embodiedAgent.unity.fixture_reset import receiver_commands
from domiknows.embodiedAgent.unity.fixture_slots import candidates, same_release
from domiknows.embodiedAgent.unity.live_actions import valid_window
from domiknows.embodiedAgent.unity.recovery import verified
from domiknows.embodiedAgent.unity.reservations import freezer_offsets


def test_horizontal_only_for_a_requested_contained_bottle():
    commands = ["[OPEN] <cupboard> (1.229)", "[GRAB] <water> (1.1001)"]
    reset = {
        "nodes": [
            {"id": 229, "class_name": "cupboard"},
            {"id": 1001, "class_name": "water"},
        ],
        "edges": [{"from_id": 1001, "to_id": 229, "relation_type": "INSIDE"}],
    }
    assert not candidates(reset, commands)
    assert candidates(reset, commands, geometry=True) == "bottle 229 1001\n"
    assert not candidates(reset, commands[:1], geometry=True)
    reset["edges"][0]["relation_type"] = "CLOSE"
    assert not candidates(reset, commands, geometry=True)


def test_native_insert_only_in_openable_washer():
    cmd = ["[PUTBACK] <clothes_pants> (1001) <washing_machine> (1000)"]
    reset = {
        "nodes": [
            {"id": 1001, "class_name": "clothespants"},
            {
                "id": 1000,
                "class_name": "washingmachine",
                "properties": ["CONTAINERS", "CAN_OPEN"],
            },
        ]
    }
    assert receiver_commands(cmd, reset) == (cmd, [])
    physical, receipts = receiver_commands(cmd, reset, garments=True)
    assert physical[0].startswith("[PUTIN]")
    assert same_release(cmd[0], physical[0], 0, receipts)
    assert not same_release(cmd[0], physical[0], 0, [])
    reset["nodes"][1]["properties"].remove("CAN_OPEN")
    assert receiver_commands(cmd, reset, garments=True) == (cmd, [])
    reset["nodes"][0]["class_name"] = "napkin"
    reset["nodes"][1]["properties"].append("CAN_OPEN")
    assert receiver_commands(cmd, reset, garments=True) == (cmd, [])


def test_only_measured_attachment_can_supply_compartment():
    pair = ("dish_soap", "dishwasher")
    parts = {
        i: [str(owner), "", "Collider", None, "False"]
        for i, owner in enumerate([1, 3, 3])
    }
    shapes = {
        i: [None, label, None, None, "box"]
        for i, label in enumerate(
            ["DishwasherDetergent", "DetergentDispenser", "DetergentDispenser"]
        )
    }
    samples = {i: [(0, None, "pose", (0, 0, 0))] for i in parts}
    reset = {
        "nodes": [{"id": 3, "class_name": "detergent_dispenser"}],
        "edges": [{"from_id": 3, "to_id": 2, "relation_type": "PART_OF"}],
    }

    def read():
        return ab.compartment(pair, "1", "2", (parts, shapes, samples), reset)

    proof = read()
    assert proof["attachment"] == "3"
    row = {"component": proof, "subject": "dish_soap_1", "destination": "dishwasher_2"}
    result = {
        "payload_id": 0,
        "support_id": 1,
        "ceiling_id": 2,
        "ceiling_gap": 0.025,
        "attachment": "3",
    }
    assert ab.verified_compartment(row, result, ab.model(pair))
    assert not ab.verified_compartment(
        row, {**result, "attachment": "7"}, ab.model(pair)
    )
    reset["edges"][0]["relation_type"] = "INSIDE"
    with pytest.raises(ValueError):
        read()
    reset["edges"][0]["relation_type"] = "ATTACHED_TO"
    samples[2].append((1, None, "pose", (1, 0, 0)))
    with pytest.raises(ValueError):
        read()
    samples[2].pop()
    shapes[0][1] = "DishSoap"
    with pytest.raises(ValueError):
        read()


def test_refinement_is_transactional(monkeypatch):
    assert len(set(freezer_offsets(True))) == 49
    assert len(freezer_offsets()) == 6
    row = {
        "subject": "food_egg_1",
        "destination": "freezer_2",
        "schedule": {"loads": [], "grabs": ["milk_3"]},
        "measurement": {"blocker": "freezer"},
    }
    original = deepcopy(row)

    def run(probe, item, retained):
        assert probe["schedule"]["dense"] and probe["schedule"]["grabs"] == ["milk_3"]
        return {"slot": {"pose": 1}}

    monkeypatch.setattr(load_search, "valid", lambda r, s: True)
    monkeypatch.setattr(load_search, "evaluate", lambda r: False)
    assert not load_search.refine_release({}, row, {}, None, run)
    assert row["schedule"] == original["schedule"]
    monkeypatch.setattr(load_search, "evaluate", lambda r: True)
    assert load_search.refine_release({}, row, {}, None, run)["slot"]
    assert row["schedule"]["dense"]
    row["measurement"]["blocker"] = "unverified prior release"
    assert not load_search.refine_release({}, row, {}, None, run)


def test_drawer_requires_stable_housing_and_linear_travel():
    row = {"subject": "nightstand_100", "action": "open", "events": []}
    reset = {
        "nodes": [{"id": 100, "class_name": "nightstand", "properties": ["CAN_OPEN"]}]
    }
    motion = {"index": 3, "marker": "OPEN", "tracks": [{"part": 2}]}
    parts = {
        j: ["100", "", name, None, "False"] for j, name in [(1, "base"), (2, "drawer")]
    }
    shapes = {j: [None, "Nightstand", None, None, "box"] for j in parts}
    pose = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1)
    samples = {
        1: [(0, None, "pose", pose)],
        2: [
            (0, None, "pose", pose),
            (1, (3, "OPEN"), "pose", (0.04, *pose[1:])),
            (2, (3, "OPEN"), "pose", (0.08, *pose[1:])),
        ],
    }

    def measure():
        return articulation.measure(row, reset, (parts, shapes, samples), motion)

    proof = measure()
    assert articulation.verified(row, proof, motion["tracks"])
    assert not articulation.verified(
        row, {**proof, "slides": [[0, 0, 0]]}, motion["tracks"]
    )
    assert not articulation.verified(
        {**row, "action": "close"}, proof, motion["tracks"]
    )
    samples[2].append((3, (3, "OPEN"), "pose", (0.1, 0.04, *pose[2:])))
    with pytest.raises(ValueError):
        measure()
    samples[2].pop()
    parts[2][2] = "unrelated"
    with pytest.raises(ValueError):
        measure()


def test_live_grip_has_the_same_receipt():
    r = {
        "source": "grip",
        "prefix": "p",
        "index": 8,
        "audit": "a" * 64,
        "recovery": {
            "method": "live-grip",
            "prefix": "p",
            "index": 8,
            "failed_attempt": "b" * 64,
            "audit": "a" * 64,
        },
    }
    assert verified(r)
    assert not verified({**r, "audit": "c" * 64})
    assert not verified({**r, "source": "checkpoint"})


def test_application_intent_does_not_remove_sweep():
    assert "binding" in articulation.applicability(
        {"class_name": "mail"}, "[OPEN] <mail> (1)"
    )
    assert "drawer" in articulation.applicability(
        {"class_name": "desk", "properties": ["SURFACES"]}, "[OPEN] <desk> (1)"
    )


def test_support_proxy_not_a_general_alias():
    plan = [
        "[FIND] <faucet> (1)",
        "[PUSH] <faucet> (1)",
        "[PUTBACK] <plate> (2) <papertray> (3)",
    ]
    proof = {
        "action_plan": plan,
        "native_commands": [plan[0], plan[2]],
        "indices": [0, 0, 1],
        "drives": ["0 live-PUSH:1 1"],
        "windows": ["1 PUTBACK 50 80"],
        "resumes": ["resume\t1\t100"],
        "support_proxy": ["3", "dishrack", "papertray"],
    }
    command = "[PUTBACK] <plate> (1.2) <dishrack> (1.3)"
    assert valid_window(proof, 2, 1, command)
    assert not valid_window(proof, 2, 1, command.replace("1.3", "1.4"))
    assert not valid_window(proof, 2, 1, command.replace("dishrack", "dishwasher"))
    assert not valid_window({**proof, "support_proxy": None}, 2, 1, command)


def test_alternate_pose_requires_matching_grab_and_native_release_window():
    from domiknows.embodiedAgent.unity import calibrated_fixtures as cf

    events = [["find", ["plate_2"]], ["grab", ["plate_2"]]]
    command = "[PUTBACK] <plate> (1.2) <dishwasher> (1.3)"
    source = {"source": "reach", "reset": "reset", "audit_sha256": "audit"}
    op = {"command": command, "rule": cf.TRANSFER, "sources": [source]}
    scene = {"scene": "s", "geometry": "reset", "probe": {"operations": {"2": op}}}
    receipt = {
        "original": "a" * 64,
        "subject": "2",
        "window": [20, 31],
        "receipt": ["reach-result", "1", "2", "pose", "orientation"],
    }
    row = {
        "index": 2,
        "events": events,
        "command": command,
        "action": "putback",
        "scene": "s",
        "source": "reach",
        "audit": "audit",
        "reset": "reset",
        "rule": cf.TRANSFER,
        "state_hash": "state",
        "prefix": cf.digest(events),
        "trace": "b" * 64,
        "subject": "plate_2",
        "destination": "dishwasher_3",
        "version": cf.VERSION,
        "grasp_trial": receipt,
    }
    assert cf.valid(row, scene)
    receipt["receipt"][1] = "0"
    assert not cf.valid(row, scene)
    receipt["receipt"][1] = "1"
    receipt["window"] = [20, 20]
    assert not cf.valid(row, scene)


def test_bottle_requires_matching_opening_and_pickup(tmp_path):
    from hashlib import sha256

    from domiknows.embodiedAgent.unity.fixture_slots import shelf_binding

    (tmp_path / "isolated30").mkdir()
    pose = "shelf-rotation\tbottle 4 9\tinitial\tside\nfit-content\tbottle 4 9\ta\tb\n"
    (tmp_path / "isolated30/p-op0.audit").write_bytes(pose.encode())
    history = {
        "source": "isolated30",
        "reset": "reset",
        "audit_sha256": sha256(pose.encode()).hexdigest(),
    }
    scene = {"cabinet": {"0": {"history": history}}}
    row = {
        "plan": "p",
        "reset": "reset",
        "subject": "water_9",
        "events": [["open", ["cupboard_4"]], ["grab", ["water_9"]]],
    }
    repair = {"slot_requests": ["bottle 4 9"]}
    base = tmp_path / "pickup"
    for placement in [pose.replace("side", "upright"), pose]:
        base.with_suffix(".audit").write_bytes(
            (placement + "shelf-extracted\t1\t9\n").encode()
        )
        if placement != pose:
            with pytest.raises(ValueError, match="Mismatched"):
                shelf_binding(tmp_path, base, row, scene, repair)
        else:
            shelf_binding(tmp_path, base, row, scene, repair)
            assert row["shelf_binding"]["grab"] == 1
