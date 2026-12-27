set -eu
source activate.sh
stage=$(mktemp -d "$R/pb47_XXXXXX")
cd "$stage"
cp -r ../vh47route/domiknows .
cat >test_vh47cal.py <<'PY'
"""Independent counterexamples for calibrated evidence from the Unity replay."""

import math
from copy import deepcopy

import numpy as np
import pytest

from domiknows.embodiedAgent.unity import article_fit, drying_platform, flap_evidence
from domiknows.embodiedAgent.unity.live_actions import valid_window


def test_multiple_resumes_are_ordered_and_bound():
    plan = ["[GRAB] <pot> (1)", "[WASH] <pot> (1)", "[PUTBACK] <pot> (1) <oven> (2)"]
    proof = {
        "action_plan": plan,
        "native_commands": [plan[0], plan[2]],
        "indices": [0, 0, 1],
        "drives": ["0 live-WASH:1 1"],
        "windows": ["1 WALK 20 40", "1 PUTBACK 41 60"],
        "resumes": ["resume\t1\t185", "resume\t1\t230"],
    }
    assert valid_window(proof, 2, 1, plan[2])
    for records in [
        proof["resumes"][::-1],
        proof["resumes"][:1],
        ["resume\t1\t185"] * 2,
        ["resume\t1\t185", "resume\t2\t230"],
    ]:
        assert not valid_window({**proof, "resumes": records}, 2, 1, plan[2])


def test_inserted_navigation_requires_original_prefix():
    plan = ["[GRAB] <cup> (1)", "[PUTBACK] <cup> (1) <sink> (2)"]
    proof = {
        "action_plan": plan,
        "before_routes": plan,
        "reference_prefix": plan,
        "native_commands": [plan[0], "[FIND] <sink> (2)", plan[1]],
        "indices": [0, 2],
        "drives": [],
        "windows": ["2 PUTBACK 41 60"],
        "resumes": ["resume\t2\t230"],
    }
    assert valid_window(proof, 1, 2, plan[1])
    assert not valid_window({**proof, "reference_prefix": []}, 1, 2, plan[1])
    proof["native_commands"][1] = "[PUTOBJBACK] <cup> (1)"
    assert not valid_window(proof, 1, 2, plan[1])


def test_platform_is_bound_to_physical_support():
    base = [[0.0, 0.0, 0.0], [0.373, 0.31, 0.25]]
    board = drying_platform.bounds(base)
    assert np.allclose(board[1] - board[0], [0.34, 0.012, 0.34])
    row = {"destination": "dishrack_15"}
    t = {
        "board": {"receiver": "15", "model": drying_platform.MODEL, "base": base},
        "support_part": drying_platform.MODEL,
        "slot": {"floor": board.tolist()},
    }
    assert drying_platform.verified(row, t)
    assert not drying_platform.verified({"destination": "dishrack_14"}, t)
    t["slot"]["floor"][0][1] += 0.01
    assert not drying_platform.verified(row, t)
    with pytest.raises(ValueError):
        drying_platform.bounds([[0, 0, 0], [0.11, 0.2, 0.24]])


def test_flap_requires_every_step_and_avatar_clearance():
    binding = {"prefix": "x", "reset": "r", "index": 1, "trace": "t", "audit": "a"}
    steps = []
    for i in range(1, 56):
        angle = 2 * i
        r = math.radians(angle)
        steps.append(
            [
                i,
                angle,
                1.0,
                0.0015,
                [0, 0, 0],
                [0, 0.04 * math.sin(r), 0.04 * math.cos(r)],
            ]
        )
    row = {
        **binding,
        "rule": "necessary_sweep_clear",
        "source": "envelope",
        "events": [["find", ["mail_1"]]],
        "action": "open",
        "subject": "mail_1",
        "measurement": {**binding, "steps": steps, "owner": "1", "verb": "OPEN"},
    }
    assert flap_evidence.certified(row)
    for col, value in [
        (0, 7),
        (1, 20),
        (2, 0.12),
        (3, 0),
        (4, [1, 0, 0]),
        (5, [0, 0, 0]),
    ]:
        bad = deepcopy(row)
        bad["measurement"]["steps"][30][col] = value
        assert not flap_evidence.certified(bad)
    assert not flap_evidence.certified({**row, "reset": "other"})
    steps.pop()
    assert not flap_evidence.certified(row)


def test_proxy_book_cannot_certify_page_insertion():
    with pytest.raises(ValueError, match="page pair"):
        article_fit.page_gap(
            {"subject": "bookmark_2", "destination": "novel_1"}, ({}, {}, {})
        )


def test_measured_capture_rejects_spill():
    pb = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    from domiknows.embodiedAgent.unity.insert_trials import dose

    p = BulletClient(connection_mode=pb.DIRECT)
    try:
        center = np.zeros(3)
        ok = dose(p, center)
        assert ok["stable"] and ok["balance"] and ok["spill"] == 0
        p.resetSimulation()
        missed = dose(p, center, 0.1)
        assert not missed["stable"] and missed["spill"] > 0
    finally:
        p.disconnect()


def test_complete_route_requires_same_reset_commands_and_all_sweeps():
    from domiknows.embodiedAgent.unity.route_selection import choose

    original = {
        "graph": "A",
        "repair": "B",
        "trace": "a",
        "audit": "b",
        "contact_samples": {"5": 0, "15": 17},
    }
    candidate = {
        **original,
        "trace": "c",
        "audit": "d",
        "contact_samples": {"5": 0, "15": 0},
    }
    assert choose(original, [candidate]) == 0
    assert choose(candidate, [original]) is None
    for changes in (
        {"graph": "C"},
        {"repair": "D"},
        {"trace": "a"},
        {"contact_samples": {"15": 0}},
        {"contact_samples": {"5": 1, "15": 0}},
    ):
        assert choose(original, [{**candidate, **changes}]) is None

PY
python -m pytest -q -rs test_vh47cal.py


