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


def coordinated(scene, row, retained, cache, run, budget=12):
    """Replan a suffix of verified loads, committing the entire suffix atomically."""
    failure = row.get("measurement") or {}
    dest = row["destination"]
    _, loaded = inventory(row, identities(row)[1])
    if (
        failure.get("slot")
        or len(loaded) < 2
        or not failure.get("occupants")
        or failure.get("blocker") in ("obstructed grasp", "unverified prior release")
    ):
        return None
    ids = sorted(loaded.values())[-3:]
    original = scene.get("calibrated_trials", {})
    # Do not change a release consumed by an intervening removal or re-grasp.
    if any(
        v["destination"] == dest and v["index"] >= ids[0] and v["index"] not in ids
        for v in original.values()
    ):
        return None
    for i in ids:
        prior = original.get(str(i))
        if (
            not prior
            or i not in cache
            or prior["destination"] != dest
            or prior["events"] != row["events"][:i]
            or loaded.get(prior["subject"]) != i
            or not prior["measurement"].get("slot")
        ):
            return None
    if row["index"] not in cache:
        return None
    initial = {k: v for k, v in retained.items() if v[0] < ids[0]}
    attempts = 0

    def search(depth, occupied, staged):
        nonlocal attempts
        last = depth == len(ids)
        i = row["index"] if last else ids[depth]
        probe = deepcopy(row if last else original[str(i)])
        tried = []
        if depth == 0:
            tried.append(probe["measurement"]["waypoints"][-1][:3])
        for _ in range(1 if last else 2):
            if attempts >= budget:
                return None
            attempts += 1
            probe["schedule"]["exclude"] = tried[:]
            measurement = run(probe, cache[i], occupied)
            if not measurement or not measurement.get("slot"):
                return None
            probe["measurement"] = measurement
            tried.append(measurement["waypoints"][-1][:3])
            proposed = dict(scene, calibrated_trials={**original, **staged})
            if not valid(probe, proposed) or not evaluate(probe):
                continue
            if last:
                return staged, measurement
            key = dest, probe["subject"]
            next_load = {**occupied, key: (i, measurement["slot"])}
            hit = search(depth + 1, next_load, {**staged, str(i): probe})
            if hit:
                return hit
        return None

    result = search(0, initial, {})
    row["coordinated_attempts"] = attempts
    if not result:
        return None
    updates, measurement = result
    for key, update in updates.items():
        original[key].update(update)
        retained[dest, update["subject"]] = (int(key), update["measurement"]["slot"])
    row["replanned"] = ids
    return measurement


def refine_release(scene, row, retained, item, run):
    """Try free rack cells or denser freezer slots without displacing earlier loads."""
    failure = row.get("measurement") or {}
    if (
        identities(row)[1] not in ("freezer", "dishwasher", "dishrack", "cupboard")
        or failure.get("slot")
        or failure.get("blocker") in ("obstructed grasp", "unverified prior release")
    ):
        return None
    probe = deepcopy(row)
    freezer = identities(row)[1] == "freezer"
    probe["schedule"]["dense" if freezer else "cells"] = True
    result = run(probe, item, retained)
    row["refinement"] = {"grid": 7 if freezer else "free cells", "blocker": (result or {}).get("blocker")}
    if not result or not result.get("slot"):
        return None
    probe["measurement"] = result
    if not valid(probe, scene) or not evaluate(probe):
        return None
    row["schedule"] = probe["schedule"]
    return result
