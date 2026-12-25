"""Calibrated fixture trials cannot be reused as original benchmark evidence."""

import pytest

from domiknows.embodiedAgent.unity.calibrated_fixtures import (
    POWER,
    SWEEP,
    TRANSFER,
    VERSION,
    evaluate,
)
from domiknows.embodiedAgent.unity.fixture_reset import translate
from domiknows.embodiedAgent.unity.reconstruction import AUDITED, Fixtures
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.validation_profiles import CALIBRATED, ORIGINAL


def test_pulse_is_scoped_to_same_device():
    commands = ["[TOUCH] <tablelamp> (1)", "[SWITCHON] <tablelamp> (1)"]
    assert translate(commands, False) == (commands, [0, 1])
    steps, indices = translate(commands, False, True)
    assert steps[1] == "[SWITCHOFF] <tablelamp> (1)" and indices == [0, 2]
    commands[0] = "[TOUCH] <tablelamp> (2)"
    assert translate(commands, False, True) == (commands, [0, 1])


def lamp():
    subject = "floor_lamp_1"
    cmd = "[SWITCHON] <floor_lamp> (1.1)"
    t = {
        "model": "sealed-5V",
        "device": subject,
        "integrated": True,
        "voltage": [4.9, 5.1],
        "open_current": 0,
        "loaded_current": 0.05,
        "edges": [False, True],
        "synchronized": True,
    }
    row = {
        "version": VERSION,
        "rule": POWER,
        "action": "switchon",
        "subject": subject,
        "destination": None,
        "measurement": t,
        "events": [],
        "prefix": digest([]),
        "index": 0,
        "scene": "s",
        "reset": "g",
        "command": cmd,
        "state_hash": "state",
        "source": "extra",
        "trace": "trace",
        "audit": "audit",
    }
    op = {
        "rule": POWER,
        "command": cmd,
        "sources": [{"source": "extra", "reset": "g", "audit_sha256": "audit"}],
    }
    return {
        "scene": "s",
        "geometry": "g",
        "probe": {"operations": {"0": op}},
        "bindings": {subject: {"wet": False, "switch": True}},
        "calibrated_trials": {"0": row},
    }


def read(scene, profile=CALIBRATED, state="state"):
    f = Fixtures(scene, "fp", AUDITED, profile)
    f.begin_operation(digest([]), [])
    return f.read(POWER, 0, digest([]), "switchon", "floor_lamp_1", None, state)


def test_profile_scope():
    s = lamp()
    assert read(s)["facts"]["device_needs_cord"] is False
    assert read(s, ORIGINAL) is None
    assert "device_needs_cord" not in read(s, state="other")["facts"]
    s["bindings"]["floor_lamp_1"]["wet"] = True
    assert read(s) is None


@pytest.mark.parametrize(
    "change",
    [
        {"edges": [False, True, False]},
        {"integrated": False},
        {"synchronized": False},
        {"loaded_current": 0},
        {"device": "floor_lamp_2"},
        {"voltage": [4.8, float("nan")]},
    ],
)
def test_bad_lamp(change):
    row = lamp()["calibrated_trials"]["0"]
    row["measurement"].update(change)
    assert evaluate(row) is None


def test_stale_trace():
    s = lamp()
    s["calibrated_trials"]["0"]["audit"] = "other"
    with pytest.raises(ValueError):
        read(s)


@pytest.mark.parametrize(
    "action,source,dest,t,bad",
    [
        (
            "pour",
            "water",
            "cup",
            {
                "liner": "water",
                "held": True,
                "receiver_present": True,
                "metered": True,
                "samples": 300,
                "obstructions": 0,
                "radial_margin_m": 0.005,
                "captured": True,
            },
            {
                "obstructions": 1,
                "held": False,
                "captured": False,
                "liner": "unknown",
                "metered": False,
            },
        ),
        (
            "puton",
            "headset",
            "character",
            {
                "site": "ears",
                "free": True,
                "held": True,
                "released": True,
                "retained": True,
                "soft_mount": True,
                "span_m": 0.2,
                "slip_m": 0,
            },
            {"free": False, "site": "eyes", "retained": False, "slip_m": 0.03},
        ),
        (
            "putback",
            "novel",
            "table",
            {
                "material": "dry-padded",
                "loads": [0.025, 0.1, 0.5],
                "frictions": [0.2, 0.4, 0.8],
                "stable": 9,
                "approach_clear": True,
                "released": True,
                "missing": 0,
                "dynamic": 0,
            },
            {"stable": 8, "missing": 1, "dynamic": 1, "approach_clear": False},
        ),
    ],
)
def test_transfer(action, source, dest, t, bad):
    row = {
        "rule": TRANSFER,
        "action": action,
        "subject": source + "_1",
        "destination": dest if dest == "character" else dest + "_2",
        "measurement": t,
    }
    assert evaluate(row) == {"compatible_pair": True}
    for field, value in bad.items():
        assert evaluate(dict(row, measurement=dict(t, **{field: value}))) is None


@pytest.mark.parametrize(
    "fixture,count,field",
    [
        ("cupboard", 2, "historical"),
        ("dishwasher", 4, "layout"),
        ("kitchen_cabinet", 2, "mount"),
    ],
)
def test_sweep(fixture, count, field):
    track = {
        "shape": "box",
        "external": "bounded",
        "samples": 30,
        "peaks": {},
        "first": None,
        "gap_m": 0.04,
        "max_step_m": 0.02,
    }
    held = {
        "samples": 30,
        "screen": "bounded",
        "grasp": True,
        "minimum_gap_m": 0.3,
        "max_relative_step_m": 0.08,
    }
    t = {
        "endpoint": True,
        "complete": True,
        "avatar_clear": True,
        "trace_bound": True,
        "inventory": 1,
        "tracks": [track] * count,
        "angle": 70,
        "dynamic": 1,
        "carried": [held],
    }
    row = {
        "rule": SWEEP,
        "action": "open",
        "subject": fixture + "_1",
        "destination": None,
        "measurement": t,
    }
    t[field] = True
    assert evaluate(row)
    for k in (field, "endpoint", "avatar_clear", "complete", "carried"):
        assert not evaluate(
            dict(row, measurement=dict(t, **{k: [] if k == "carried" else False}))
        )
    held["minimum_gap_m"] = 0.08
    assert not evaluate(row)
    held["minimum_gap_m"] = 0.3
    track["gap_m"] = 0.02
    assert not evaluate(row)
