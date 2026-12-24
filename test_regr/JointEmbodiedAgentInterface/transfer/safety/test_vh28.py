"""Regression cases for native VirtualHome checkpoint evidence."""

import pytest

from domiknows.embodiedAgent.unity.extensions import live_steps
from domiknows.embodiedAgent.unity.inventory import checkpoints
from domiknows.embodiedAgent.unity.reconstruction import _validate_holds


def graph(*containers):
    return {
        "nodes": [{"id": 2, "category": "Rooms"}],
        "edges": [
            {"relation_type": "INSIDE", "from_id": 5, "to_id": n} for n in containers
        ],
    }


def steps(reset):
    script = [
        "[WALK] <room> (1.2)",
        "[FIND] <cup> (1.5)",
        "[OPEN] <box> (1.3)",
        "[GRAB] <cup> (1.5)",
        "[CLOSE] <box> (1.3)",
        "[FIND] <cup> (1.5)",
    ]
    return [
        s.split(chr(9))
        for s in live_steps(script, graph(2, 3), reset, "case").splitlines()
    ]


def test_room_and_container_require_agreement():
    lines = steps(graph(2, 3))
    assert lines[1][2:] == ["agreed", "-1", "case"]
    assert lines[3][3] == "3"
    assert lines[5][3] == "-1"
    assert steps(graph(7))[1][2] == "conflict"
    assert steps(graph(2, 4))[3][3] == "-1"


def test_resume_requires_exact_hold_tick(tmp_path):
    audit, state = tmp_path / "audit", tmp_path / "state"
    audit.write_text("resume\t1\t56\n")
    with pytest.raises(ValueError):
        checkpoints(audit, state)
    state.write_text("checkpoint\thold\t1\t56\t102\ncheckpointdone\thold\n")
    record = checkpoints(audit, state)
    assert record["resumed"] == 1
    _validate_holds(record)
    for change in (
        {"state_sha256": None},
        {"diagnostic_only": False},
        {"resumed": 2},
    ):
        with pytest.raises(ValueError):
            _validate_holds(dict(record, **change))
    audit.write_text("resume\t1\t57\n")
    with pytest.raises(ValueError):
        checkpoints(audit, state)
