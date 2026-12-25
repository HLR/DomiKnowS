"""Test measured loading paths in a Y-up clone. No extrapolation across loads."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import release_trial, solid
from .scan import analyze, refined_track

LINERS = {
    "dishwasher": (
        "padded-rack",
        {"plate", "cup", "fork", "spoon", "drinking_glass", "bowl", "knife"},
    ),
    "freezer": (
        "food-bin",
        {
            "food_food",
            "milk",
            "food_egg",
            "food_chicken",
            "food_cheese",
            "food_fish",
            "food_turkey",
            "food_vegetable",
        },
    ),
    "washing_machine": (
        "laundry-drum",
        {
            "clothes_jacket",
            "clothes_pants",
            "clothes_shirt",
            "clothes_underwear",
            "clothes_dress",
        },
    ),
}


def admissible(source, receiver, action, result):
    if receiver not in LINERS or source not in LINERS[receiver][1]:
        return False
    return (
        action == ("putin" if receiver == "freezer" else "putback")
        and result.get("liner") == LINERS[receiver][0]
        and result.get("accessible") is True
        and result.get("retained") is True
        and result.get("clear") is True
        and result.get("inside") is True
        and result.get("settled") == 9
        and result.get("dynamic") == 0
        and result.get("missing") == 0
        and result.get("samples", 0) > 1
        and 0 <= result.get("drift", 1) <= 0.002
    )


def trial(p, data, n, row, pair):
    _source, receiver = pair
    if receiver not in LINERS:
        return None
    opened = False
    loaded = set()
    for verb, args in row["events"]:
        if not args:
            continue
        if args[0] == row["destination"]:
            if verb in ("open", "close"):
                opened = verb == "open"
            if verb in ("putin", "putback"):
                loaded.add(args[-1])
        if verb == "grab":
            loaded.discard(args[0])

    def probe(p, i, dest, parts, shapes, bodies, track):
        body, initial, radius, kind = bodies[i]
        result = {
            "liner": LINERS[receiver][0],
            "accessible": opened,
            "kind": kind,
            "samples": 0,
        }
        fixed = {b[0]: j for j, b in bodies.items() if j != i}
        required = {x.rsplit("_", 1)[1] for x in loaded}
        result["retained"] = required <= {parts[j][0] for j in fixed.values()}
        support_ids = []
        for other, j in fixed.items():
            if parts[j][0] != str(dest) or bodies[j][3] != "box":
                continue
            if receiver == "dishwasher" and "tray" not in shapes[j][1].lower():
                continue
            lo, hi = map(np.asarray, p.getAABB(other))
            axes = Rotation.from_quat(bodies[j][1][3:7]).as_matrix()
            if np.min(np.max(abs(axes), axis=0)) < 0.99999:
                continue
            support_ids.append((other, lo, hi))
        result["supports"] = len(support_ids)
        if not support_ids or not opened or not result["retained"]:
            return result
        # Interpolate even while Unity disables collision on a grasped payload.
        for _, _, _, pose in refined_track(
            [(0, None, "start", initial)] + track, radius, 0.001
        ):
            p.resetBasePositionAndOrientation(body, pose[:3], pose[3:7])
            result["samples"] += 1
            lo, hi = map(np.asarray, p.getAABB(body))
            for other, _ in p.getOverlappingObjects(lo - 0.002, hi + 0.002) or ():
                if other not in fixed:
                    continue
                if p.getClosestPoints(body, other, 0.002):
                    result["blocker"] = parts[fixed[other]][1]
                    return result
        result["clear"] = True
        final = track[-1][-1]
        fields = shapes[i][4:]
        if kind == "mesh_hull":
            fields = ["convex", fields[1]]
        shape = solid(p, fields, np.array(final[7:]))[0]
        p.removeBody(body)
        for support, a, b in support_ids:
            if not (
                0 <= lo[1] - b[1] <= 0.004
                and np.all(lo[[0, 2]] >= a[[0, 2]])
                and np.all(hi[[0, 2]] <= b[[0, 2]])
            ):
                continue
            # Bound the usable storage cell by the next shelf and the fixture envelope.
            top = min(
                [
                    low[1]
                    for _, low, high in support_ids
                    if low[1] > b[1] + 0.01
                    and np.all(low[[0, 2]] < hi[[0, 2]])
                    and np.all(high[[0, 2]] > lo[[0, 2]])
                ]
                + [max(high[1] for _, _, high in support_ids)]
            )
            if top < hi[1] + 0.002:
                continue
            result["inside"] = True
            bounds = ([a[0], b[1], a[2]], [b[0], top, b[2]])
            drift = []
            result["settled"] = sum(
                release_trial(
                    p, shape, final[:7], support, mass, mu, bounds=bounds, drift=drift
                )
                for mass in (0.025, 0.1, 0.5)
                for mu in (0.2, 0.4, 0.8)
            )
            if len(drift) == 9:
                result["drift"] = max(drift)
            return result
        return result

    motion = analyze(p, data, n, row["command"], payload_test=probe)
    if not motion or not motion.get("payload_trial"):
        return None
    return dict(
        motion["payload_trial"], dynamic=motion["dynamic"], missing=motion["missing"]
    )
