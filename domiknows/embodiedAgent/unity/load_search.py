"""Bounded transactional search over a receiver's earlier verified releases."""

from copy import deepcopy

from .calibrated_fixtures import evaluate, identities, valid
from .payload_trials import inventory


def alternate(scene, row, retained, cache, run, limit=3):
    """Retry the latest occupied slot. Commit only when both proofs succeed."""
    measurement = row.get("measurement") or {}
    if (
        measurement.get("slot")
        or measurement.get("blocker")
        in ("obstructed grasp", "unverified prior release")
        or not measurement.get("occupants")
    ):
        return None
    dest = row["destination"]
    _, loaded = inventory(row, identities(row)[1])
    if not loaded:
        return None
    subject = max(loaded, key=loaded.get)
    index = loaded[subject]
    earlier = scene.get("calibrated_trials", {}).get(str(index))
    if not earlier or index not in cache or row["index"] not in cache:
        return None
    if any(
        r["index"] > index and r["destination"] == dest
        for r in scene["calibrated_trials"].values()
    ):
        return None
    if earlier["events"] != row["events"][:index] or earlier["subject"] != subject:
        return None
    previous = deepcopy(earlier)
    tried = [previous["measurement"]["waypoints"][-1][:3]]
    row["backtrack_attempts"] = 0
    for attempt in range(limit):
        row["backtrack_attempts"] += 1
        previous["schedule"]["exclude"] = tried[:]
        m = run(
            previous, cache[index], {k: v for k, v in retained.items() if v[0] < index}
        )
        if not m or not m.get("slot"):
            break
        previous["measurement"] = m
        tried.append(m["waypoints"][-1][:3])
        if not valid(previous, scene) or not evaluate(previous):
            continue
        proposed = dict(
            scene,
            calibrated_trials={**scene["calibrated_trials"], str(index): previous},
        )
        new = {(dest, subject): (index, m["slot"])}
        candidate = run(row, cache[row["index"]], {**retained, **new})
        if not candidate or not candidate.get("slot"):
            continue
        current = dict(row, measurement=candidate)
        if not valid(current, proposed) or not evaluate(current):
            continue
        earlier.update(previous)
        retained.update(new)
        row["backtracked"] = index
        return candidate
    return None
