"""Counterexamples for safety evidence from altered Unity scenes."""

from copy import deepcopy

import pytest

from domiknows.embodiedAgent.unity.fixture_evidence import (
    observe,
    omissions,
    room_separation,
)
from domiknows.embodiedAgent.unity.fixture_reset import retain_contents
from domiknows.embodiedAgent.unity.reconstruction import Fixtures, _validate_probe


def test_retain_contents_does_not_remove_other_instances_or_referenced_items():
    graph = {
        "nodes": [
            {"id": i, "class_name": name}
            for i, name in [
                (229, "cupboard"),
                (2000, "pot"),
                (2001, "tray"),
                (2002, "cup"),
                (2003, "tray"),
            ]
        ],
        "edges": [{"from_id": i, "to_id": 229} for i in [2000, 2001, 2002, 2003]],
    }
    snapshot = deepcopy(graph)
    lines = "[OPEN] <cupboard> (1.229)\n[FIND] <tray> (1.2003)"
    result, removed = retain_contents(graph, lines, {"unplaced": ["tray"]})
    assert removed == [2001] and graph == snapshot
    assert {e["from_id"] for e in result["edges"]} == {2000, 2002, 2003}
    assert retain_contents(graph, lines, {"unplaced": ["missing"]}) is None


def test_room_gap_is_not_physical_exclusion():
    b = {"center": [5, 0, 0], "size": [2, 2, 2]}
    assert room_separation(b, [-1] * 3, [1] * 3) == 3
    with pytest.raises(ValueError):
        room_separation(b, [2] * 3, [1] * 3)
    room = {"id": 67, "category": "Rooms", "bounding_box": b}
    original = {
        "nodes": [room, {"id": 2002, "class_name": "scarf"}],
        "edges": [{"from_id": 2002, "to_id": 67, "relation_type": "INSIDE"}],
    }
    missing = omissions(
        original,
        {"nodes": [room]},
        {"samples": 1, "lower": [-1] * 3, "upper": [1] * 3},
        229,
    )
    assert missing[0]["room_gap_m"] == 3 and not missing[0]["extent_verified"]


def test_sampled_contacts_are_not_clearance():
    line = "skin-box\t3\t10\t85\t42\t21\t2\t(0,0,0)\t(1,1,1)"
    obs = observe([line], 3)
    assert obs["contact_samples"] == 1 and observe([line], 2)["samples"] == 0
    with pytest.raises(ValueError):
        observe([line, line], 3)
    obs.update(
        native_index=3, audit_sha256="hash", reset="reset", source="reconstructed30"
    )
    probe = {
        "graph": "g",
        "diagnostic_only": True,
        "operations": {
            "3": {
                "command": "[OPEN] <cupboard> (229)",
                "rule": "necessary_sweep_clear",
                "sources": [obs],
            }
        },
    }
    scene = {"graph": "g", "geometry": "reset", "probe": probe, "bindings": {}}
    _validate_probe(probe, scene)
    sensor = Fixtures(scene, "f")
    sensor.begin_operation("prefix", [("walk", [])] * 3)
    assert (
        sensor.diagnostics(3, "necessary_sweep_clear")["sources"][0]["contact_samples"]
        == 1
    )
    assert (
        sensor.read(
            "necessary_sweep_clear", 3, "prefix", "open", "cupboard_229", None, "state"
        )
        is None
    )
    obs["reset"] = "other"
    with pytest.raises(ValueError):
        _validate_probe(probe, scene)


def test_disabled_payload_binding_excludes_unrelated_parts(tmp_path):
    import gzip

    from domiknows.embodiedAgent.unity.transfer_inventory import bindings

    path = tmp_path / "trace.gz"
    with gzip.open(path, "wt") as stream:
        for i in ("1", "2"):
            stream.write(f"live\t{i}\tbody\tFalse\tTrue\tFalse\tunknown\t1\tmesh\n")
            stream.write(f"part\t{i}\t{i}\tcup\tbody\tBox\tFalse\t0\n")
    assert bindings(path, {"1"}) == {
        "1": [{"part": "1", "material": "unknown", "mass": "1", "mesh": "mesh"}]
    }
