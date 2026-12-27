"""Regression checks against the independently collected Unity outputs."""

import json

import pytest

from test_regr.runs.replay_unity_stops_20261225.compare import BASE, HERE, index, verify_extraction


def observation():
    trace = json.loads((HERE / "observations.json").read_text())["710_2"]
    return trace["after"], trace["binding"]["native_commands"]


def test_reapproach_requires_verified_sight():
    events, commands = observation()
    assert any(e.startswith("reroute\t1001\t") and not e.endswith("blocked") for e in events)
    verify_extraction(events, commands)
    with pytest.raises(AssertionError):
        verify_extraction([e for e in events if not e.startswith("shelf-visible")], commands)


def test_wrong_target_or_unfinished_grab():
    events, commands = observation()
    commands[5] = commands[5].replace("(1001)", "(1002)")
    with pytest.raises(AssertionError):
        verify_extraction(events, commands)
    events, commands = observation()
    with pytest.raises(AssertionError):
        verify_extraction([s for s in events if not s.startswith("resume\t5\t")], commands)


def test_blocked_views_and_prefixes_never_count_as_completions():
    rows = index(HERE / "results.jsonl", lambda r: r["key"])
    for key in ("446_2", "392_2", "341_1"):
        assert rows[key]["status"] == "unsuccessful"
        assert "visibility" in rows[key]["message"]
    for key in ("181_2", "317_2", "755_2"):
        assert rows[key]["prefix_attempt"]["status"] == "completed"
        assert rows[key]["status"] == "unsuccessful"
        assert rows[key]["handoff"]["status"] == "checkpoint_unavailable"


def test_replayed_coverage_and_no_lost_completions():
    old, now = [index(folder / "results.jsonl", lambda r: r["key"]) for folder in (BASE, HERE)]
    assert len(now) == 207 and old.keys() == now.keys()
    for key, row in old.items():
        if row["status"] == "completed":
            assert now[key] == row
    for key in ("532_1", "710_2", "788_1"):
        assert old[key]["status"] == "unsuccessful" and now[key]["status"] == "completed"
