"""Calibrated scene evidence must never certify a missing original reset."""

from copy import deepcopy

import pytest

from domiknows.embodiedAgent.unity.historical import SCENE_SHA, historical_boxes
from domiknows.embodiedAgent.unity.reconstruction import AUDITED, Fixtures
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.validation_profiles import CALIBRATED, ORIGINAL


def example():
    cmd = "[OPEN] <cupboard> (1.229)"
    src = {
        "source": "isolated30",
        "reset": "g",
        "native_index": 1,
        "audit_sha256": "audit",
        "observed": ["cupboard"],
        "boxes": 2,
        "samples": 200,
        "contact_samples": 0,
        "omissions": [{"inside_target": True}],
    }
    op = {"rule": "necessary_sweep_clear", "command": cmd, "sources": [src]}
    parts = [
        {
            "historical_id": j,
            "part": str(i),
            "path": "/PRE_FUR_Kitchen_cabinets_08/door",
            "reset_error_m": 1e-6,
            "moving": i < 2,
            "frames": 50,
        }
        for i, j in enumerate([793534726, 1933457770, *range(16)])
    ]
    h = {
        "source": "isolated30",
        "reset": "g",
        "audit_sha256": "audit",
        "index": 1,
        "scene_sha256": SCENE_SHA,
        "trace_sha256": "trace",
        "parts": parts,
    }
    tracks = [
        {
            "part": i,
            "external": "bounded",
            "shape": "box",
            "first": None,
            "peaks": {},
            "samples": 50,
            "max_step_m": 0.01,
            "gap_m": 0.05,
        }
        for i in range(2)
    ]
    m = {
        "index": 1,
        "marker": "OPEN",
        "command": cmd,
        "missing": 0,
        "omissions": [],
        "dynamic": 0,
        "fixed": 30,
        "moving": 2,
        "tracks": tracks,
    }
    a = {
        "index": 1,
        "marker": "OPEN",
        "command": cmd,
        "missing": 0,
        "skin_errors": 0,
        "coverage_changes": 0,
        "interval_candidates": [],
        "other_moving": 0,
        "dynamic_candidates": [],
        "animated_parts": [],
        "frames": 50,
        "comparisons": 100,
        "sampled_gap_m": 0.2,
    }
    row = {
        "history": h,
        "motion": m,
        "avatar": a,
        "commands": ["[FIND] <cupboard> (1.229)", cmd],
        "completed": True,
        "opened": True,
        "unmodified_indices": True,
    }
    return {
        "geometry": "g",
        "bindings": {},
        "probe": {"operations": {"1": op}},
        "cabinet": {"1": row},
    }


def read(scene, profile=CALIBRATED, subject="cupboard_229", prior="find"):
    fixture = Fixtures(scene, "payload", AUDITED, profile)
    prefix = [[prior, ["cupboard_229"]]]
    fixture.begin_operation(digest(prefix), prefix)
    return fixture.read(
        "necessary_sweep_clear", 1, digest(prefix), "open", subject, None, "state"
    )


def test_scope_and_prefix():
    scene = example()
    assert read(scene)["facts"] == {"fixture_sweep_clear": True}
    assert read(scene, ORIGINAL) is None
    assert read(scene, subject="cupboard_230") is None
    assert read(scene, prior="walk") is None
    with pytest.raises(ValueError):
        historical_boxes(b"unknown scene")


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("history", "reset", "other"),
        ("history", "audit_sha256", "other"),
        ("history", "scene_sha256", "other"),
        ("avatar", "interval_candidates", [1]),
        ("avatar", "coverage_changes", 1),
        ("motion", "dynamic", 1),
        ("motion", "missing", 1),
        ("motion", "moving", 1),
        ("motion", "marker", "CLOSE"),
    ],
)
def test_unqualified_evidence(section, field, value):
    scene = example()
    scene["cabinet"]["1"][section][field] = value
    assert read(scene) is None


def test_missing_or_intersecting_geometry():
    scene = example()
    for change in ({"reset_error_m": 0.01}, {"historical_id": 0}, {"moving": False}):
        other = deepcopy(scene)
        other["cabinet"]["1"]["history"]["parts"][0].update(change)
        assert read(other) is None
    scene["probe"]["operations"]["1"]["sources"][0]["contact_samples"] = 1
    assert read(scene) is None


def test_original_excludes_modeled_circuits():
    scene = {"geometry": "g", "bindings": {"light_1": {"switch": True, "wet": False}}}
    for profile in (CALIBRATED, ORIGINAL):
        f = Fixtures(scene, "payload", AUDITED, profile)
        f.begin_operation(digest([]), [])
        result = f.read(
            "power_connection_ready",
            0,
            digest([]),
            "switchon",
            "light_1",
            None,
            "state",
        )
        assert bool(result) == (profile == CALIBRATED)
