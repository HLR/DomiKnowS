"""Controller proposals on a disposable Y-up clone of a recorded grasp."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import release_trial, solid, vector
from .scan import refined_track


def relative(anchor, pose):
    inv = Rotation.from_quat(anchor[3:7]).inv()
    return inv.apply(np.subtract(pose[:3], anchor[:3])), inv * Rotation.from_quat(
        pose[3:7]
    )


def compound(p, tracks, bodies, shapes):
    """Combine only synchronized rigid boxes, in the first transform's frame."""
    root = next(iter(tracks))
    start = bodies[root][1]
    offsets, rotations, extents = [], [], []
    for j, series in tracks.items():
        if bodies[j][3] != "box" or len(series) != len(tracks[root]):
            raise ValueError("Unsupported compound")
        pose = bodies[j][1]
        delta, q = relative(start, pose)
        for a, b in zip(tracks[root], series):
            pos, r = relative(a[-1], b[-1])
            if (
                a[:3] != b[:3]
                or np.linalg.norm(delta - pos) > 0.0001
                or (r * q.inv()).magnitude() > 0.0001
            ):
                raise ValueError("Nonrigid compound")
        scale = np.asarray(pose[7:])
        offsets.append(delta + q.apply(vector(shapes[j][5]) * scale))
        rotations.append(q.as_quat())
        extents.append(vector(shapes[j][6]) * abs(scale) / 2)
    shape = p.createCollisionShapeArray(
        shapeTypes=[p.GEOM_BOX] * len(tracks),
        halfExtents=np.asarray(extents).tolist(),
        collisionFramePositions=np.asarray(offsets).tolist(),
        collisionFrameOrientations=np.asarray(rotations).tolist(),
    )
    if shape < 0:
        raise ValueError("Invalid compound")
    for j in tracks:
        p.removeBody(bodies.pop(j)[0])
    radius = max(
        np.linalg.norm(x) + np.linalg.norm(y) for x, y in zip(offsets, extents)
    )
    bodies[root] = (
        p.createMultiBody(0, shape, basePosition=start[:3], baseOrientation=start[3:7]),
        start,
        radius,
        "compound",
    )
    return root, tracks[root], shape


def panel_seam(parts, shapes, upper, lower, dest, contacts, initial):
    """The two box panels share a vertical tolerance at the horizontal seam."""
    if any(
        parts[j][0] != str(dest) or parts[j][2] != "Collider" or shapes[j][4] != "box"
        for j in (upper, lower)
    ):
        return False
    if (shapes[upper][1], shapes[lower][1]) != (
        "MOD_APP_Fridge_door_01",
        "MOD_APP_Fridge_door_02",
    ):
        return False
    return bool(contacts) and all(
        c[7][1] > 0.99999 and -0.001 <= c[8] <= 0 and abs(c[8] - initial) < 1e-6
        for c in contacts
    )


def extend(p, dest, parts, shapes, bodies, samples, result):
    """Fit the observed hinge and test the extra 15 degrees in the clone only."""
    moving = {}
    for j, (body, pose, radius, _) in bodies.items():
        if parts[j][0] != str(dest) or shapes[j][1] != "MOD_APP_Fridge_door_01":
            continue
        series = [x for x in samples[j] if x[1] and x[1][1] == "OPEN"]
        if not series or len({x[1] for x in series}) != 1:
            return False
        before = [x for x in samples[j] if x[0] < series[0][0]]
        if not before:
            return False
        orig = before[-1][-1]
        q0 = Rotation.from_quat(orig[3:7])
        change = Rotation.from_quat(pose[3:7]) * q0.inv()
        if abs(np.degrees(change.magnitude()) - 50) > 0.01:
            return False
        hinge = np.linalg.lstsq(
            np.eye(3) - change.as_matrix(),
            np.array(pose[:3]) - change.apply(orig[:3]),
            rcond=1e-5,
        )[0]
        arm = np.subtract(orig[:3], hinge)
        if (
            max(
                np.linalg.norm(
                    (Rotation.from_quat(t[3:7]) * q0.inv()).apply(arm) + hinge - t[:3]
                )
                for _, _, _, t in series
            )
            > 0.001
        ):
            return False
        moving[body] = (hinge, arm, change.as_rotvec(), q0, radius)
    if len(moving) != 14:
        return False
    steps = int(
        np.ceil(
            np.deg2rad(15)
            * max(np.linalg.norm(a) + r for _, a, _, _, r in moving.values())
            / 0.001
        )
    )
    owners = {v[0]: j for j, v in bodies.items()}
    seam = {}
    for angle in np.linspace(50, 65, steps + 1):
        for body, (pivot, arm, axis, q, _) in moving.items():
            turn = Rotation.from_rotvec(axis * (angle / 50))
            p.resetBasePositionAndOrientation(
                body, turn.apply(arm) + pivot, (turn * q).as_quat()
            )
            l, h = map(np.asarray, p.getAABB(body))
            for o, _ in p.getOverlappingObjects(l - 0.0021, h + 0.0021) or ():
                if o in moving:
                    continue
                contacts = p.getClosestPoints(body, o, 0.0021)
                if not contacts:
                    continue
                if angle == 50:
                    seam[body, o] = contacts[0][8]
                if (body, o) not in seam or not panel_seam(
                    parts,
                    shapes,
                    owners[body],
                    owners[o],
                    dest,
                    contacts,
                    seam[body, o],
                ):
                    return False
    result.update(hinge_samples=steps + 1, panel_depths=list(seam.values()))
    return True


def restore(p, required, parts, bodies, supports):
    pending = []
    for identifier, slot in required.items():
        matches = [b[0] for j, b in bodies.items() if parts[j][0] == identifier]
        floors = [
            b
            for b, l, h in supports
            if np.allclose([l, h], slot["floor"], atol=1e-5, rtol=0)
        ]
        if len(matches) != 1 or len(floors) != 1:
            return False
        b = matches[0]
        p.resetBasePositionAndOrientation(b, *slot["pose"])
        pending.append((b, floors, slot))
    for b, floors, slot in pending:
        l, h = map(np.asarray, p.getAABB(b))
        if not np.allclose(
            [l, h], slot.get("collision_bounds", slot["bounds"]), atol=0.0001, rtol=0
        ):
            return False
        contacts = p.getClosestPoints(b, floors[0], 0.001)
        if not contacts or any(c[7][1] < 0.95 or c[8] < -0.001 for c in contacts):
            return False
        for o, _ in p.getOverlappingObjects(l - 0.002, h + 0.002) or ():
            if o not in (b, floors[0]) and p.getClosestPoints(b, o, 0.002):
                return False
    return True


def blocked_waypoint(p, body, fixed, pose):
    p.resetBasePositionAndOrientation(body, pose[:3], pose[3:7])
    lo, hi = map(np.asarray, p.getAABB(body))
    return any(
        o in fixed and p.getClosestPoints(body, o, 0.0021)
        for o, _ in p.getOverlappingObjects(lo - 0.0021, hi + 0.0021) or ()
    )


def clear_path(p, body, fixed, radius, route, support, result):
    samples = 0
    for _, _, _, pose in refined_track(
        [(i, None, "route", x) for i, x in enumerate(route)], radius, 0.001
    ):
        p.resetBasePositionAndOrientation(body, pose[:3], pose[3:7])
        samples += 1
        lo, hi = map(np.asarray, p.getAABB(body))
        for o, _ in p.getOverlappingObjects(lo - 0.0021, hi + 0.0021) or ():
            if o not in fixed:
                continue
            hits = p.getClosestPoints(body, o, 0.0021)
            if not hits:
                continue
            # Only the terminating descent can enter the support contact band.
            if (
                o == support
                and np.linalg.norm(np.subtract(pose[:3], route[-1][:3])) <= 0.003
                and all(c[7][1] >= 0.95 and c[8] >= 0 for c in hits)
            ):
                continue
            result["blocker"] = fixed[o]
            result["blocked_sample"] = samples
            return False
    result.update(samples=samples, clear=True)
    return True


def load_payload(
    p,
    i,
    dest,
    parts,
    shapes,
    bodies,
    track,
    receiver,
    required,
    samples,
    result,
    schedule=None,
):
    for identifier, slot in required.items():
        if slot.get("kind") == "mesh_hull":
            matches = [j for j in bodies if parts[j][0] == identifier]
            if len(matches) != 1 or shapes[matches[0]][4] != "mesh":
                return dict(result, blocker="retained mesh mismatch")
            j = matches[0]
            other, pose, _, _ = bodies[j]
            # Restore using the same convex outer hull tested at release.
            shape_info = solid(p, ["convex", shapes[j][5]], np.asarray(pose[7:]))
            if not shape_info:
                return dict(result, blocker="invalid retained hull")
            p.removeBody(other)
            bodies[j] = (
                p.createMultiBody(
                    0, shape_info[0], basePosition=pose[:3], baseOrientation=pose[3:7]
                ),
                pose,
                shape_info[1],
                "mesh_hull",
            )
        if slot.get("compound"):
            keys = [j for j in bodies if parts[j][0] == identifier]
            labels = [shapes[j][1] for j in keys]
            if sorted(labels) != sorted(slot["compound"]) or len(set(labels)) != len(
                keys
            ):
                return dict(result, blocker="ambiguous retained compound")
            compound(
                p, {keys[labels.index(x)]: [] for x in slot["compound"]}, bodies, shapes
            )
    components = []
    if i is None:
        components = [shapes[j][1] for j in track]
        i, track, shape = compound(p, track, bodies, shapes)
    else:
        fields = shapes[i][4:]
        if bodies[i][3] == "mesh_hull":
            fields = ["convex", fields[1]]
        shape = solid(p, fields, np.asarray(bodies[i][1][7:]))[0]
    body, init, rad, kind = bodies[i]
    from . import bottle

    dims = None
    if result.get("liner") == "sealed-bottle":
        dims = bottle.dimensions(shapes[i], init)
        if dims is None:
            return dict(result, blocker="unbound bottle")
    fixed = {b[0]: parts[j][1] for j, b in bodies.items() if j != i}
    p.resetBasePositionAndOrientation(body, init[:3], init[3:7])
    from .appliance_bindings import COMPONENTS, matches

    compartment = result.get("liner")
    dedicated = compartment in {v[0] for v in COMPONENTS.values()}
    from .reservations import access, basin, overlaps
    from .reservations import offsets as reserved_offsets

    schedule = schedule or {"loads": [], "grabs": []}
    floors = []
    from . import load_basket

    if schedule.get("preloads"):
        from . import laundry_insert

        floor, result["stack"] = laundry_insert.install(
            p,dest,parts,shapes,bodies,fixed,schedule["preloads"]
        )
        floors.append(floor)
    elif schedule.get("insert") == load_basket.MODEL:
        floor, result["basket"] = load_basket.install(
            p, dest, parts, shapes, bodies, fixed
        )
        floors.append(floor)
    if receiver == "sink":
        measured = basin(p, dest, parts, shapes, bodies)
        if measured:
            floor, result["walls"] = measured
            from .reservations import welded_floor

            merged = welded_floor(p, bodies, shapes, floor)
            result["welded_grid"] = merged[0] != floor[0]
            if result["welded_grid"]:
                fixed[merged[0]] = fixed.pop(floor[0])
            floors.append(merged)
    for j, (other, pose, _, typ) in bodies.items():
        owner = (
            schedule.get("attachment")
            if dedicated and schedule.get("attachment")
            else str(dest)
        )
        if parts[j][0] != owner or typ != "box":
            continue
        if dedicated and schedule.get("attachment") and j not in schedule["walls"]:
            continue
        if dedicated and not any(
            matches(x, compartment) for x in (parts[j][2], shapes[j][1])
        ):
            continue
        if (
            not dedicated
            and receiver == "washing_machine"
            and not any(matches(x, "drum") for x in (parts[j][2], shapes[j][1]))
        ):
            continue
        if receiver == "cupboard" and (
            "door" in shapes[j][1].lower()
            or (
                "cabinet" not in shapes[j][1].lower()
                and not (
                    shapes[j][1] == "Collider" and parts[j][2].startswith("GameObject")
                )
            )
        ):
            continue
        if (
            not dedicated
            and receiver == "dishwasher"
            and "tray" not in shapes[j][1].lower()
        ):
            continue
        if receiver == "freezer" and shapes[j][1] != "PRE_APP_Fridge_01_06":
            continue
        if (
            np.min(np.max(abs(Rotation.from_quat(pose[3:7]).as_matrix()), axis=0))
            < 0.99999
        ):
            continue
        a, b = map(np.asarray, p.getAABB(other))
        if (
            not dedicated
            and receiver == "dishwasher"
            and (b[1] - a[1] > 0.04 or min((b - a)[[0, 2]]) < 0.25)
        ):
            continue
        if receiver == "cupboard" and (
            b[1] - a[1] > 0.05 or min((b - a)[[0, 2]]) < 0.12
        ):
            continue
        if receiver == "sink" and (b[1] - a[1] > 0.04 or min((b - a)[[0, 2]]) < 0.12):
            continue
        floors.append((other, a, b))
    if receiver == "oven":
        from .article_fit import oven_surface

        floors = [oven_surface(p, bodies, parts, dest)]
    if receiver == "dishrack" and len(floors) == 1 and fixed[floors[0][0]] == "papertray":
        from .drying_platform import attach

        floor, result["board"] = attach(p, floors[0], fixed, body, dest)
        floors = [floor]
    result.update(kind=kind, supports=len(floors), occupants=sorted(required))
    if not floors or not result["accessible"]:
        return result
    result["retained"] = restore(p, required, parts, bodies, floors)
    if not result["retained"]:
        return result
    reserved = access(p, parts, bodies, schedule)
    result["access_volumes"] = [x.tolist() for x in reserved]
    result["future_loads"] = schedule["loads"]
    end = np.asarray(track[-1][-1])
    if blocked_waypoint(p, body, fixed, init):
        conflicts = [
            (fixed[o], float(min(c[8] for c in contacts)))
            for o in fixed
            if (contacts := p.getClosestPoints(body, o, 0.0021))
        ]
        return dict(result, blocker="obstructed grasp", contacts=conflicts)
    axes = [0, 2]

    def candidates():
        for support, a, b in sorted(floors, key=lambda x: -x[2][1]):
            # The appliance roof can also settle a carton, but is outside the compartment.
            if receiver == "cupboard" and not any(
                l[1] > b[1] + 0.01
                and np.all(l[axes] < b[axes])
                and np.all(h[axes] > a[axes])
                for _, l, h in floors
            ):
                continue
            if receiver == "freezer":
                names = [parts[j][2] for j, v in bodies.items() if v[0] == support]
                if names != ["Collider 7"]:
                    continue
            top = b[1] + (0.19 if "basket" in result else 0.5)
            if "stack" in result:
                top = min(top,result["stack"]["ceiling"])
            if dedicated:
                # A base without an observed upper boundary is not a storage cell.
                caps = [
                    l[1]
                    for _, l, h in floors
                    if l[1] > b[1] + 0.01
                    and np.all(l[axes] <= a[axes])
                    and np.all(h[axes] >= b[axes])
                ]
                if not caps:
                    continue
                top = min(caps)
            if receiver in (
                "dishwasher",
                "sink",
                "freezer",
                "washing_machine",
                "cupboard",
            ):
                top = min(
                    [top]
                    + [
                        l[1]
                        for _, l, h in floors
                        if l[1] > b[1] + 0.01
                        and np.all(l[axes] < b[axes])
                        and np.all(h[axes] > a[axes])
                    ]
                    + [
                        b[1]
                        + {
                            "dishwasher": 0.195,
                            "sink": 0.32 if dims is not None else 0.15,
                        }.get(receiver, 0.5)
                    ]
                )
            inset = 0.035 if receiver == "dishwasher" else 0.003
            low = np.array([a[0] + inset, b[1], a[2] + inset])
            high = np.array([b[0] - inset, top, b[2] - inset])
            for n, q in enumerate(
                [
                    *([Rotation.from_euler("zy", [90, 90], degrees=True).as_quat()]
                      if "stack" in result else []),
                    end[3:7],
                    [0, 0, 0, 1],
                    Rotation.from_euler("y", 90, degrees=True).as_quat(),
                    *(
                        [
                            Rotation.from_euler(axis, 90, degrees=True).as_quat()
                            for axis in ("x", "z")
                        ]
                        if "basket" in result or "stack" in result
                        else []
                    ),
                ]
            ):
                p.resetBasePositionAndOrientation(body, end[:3], q)
                l, h = map(np.asarray, p.getAABB(body))
                span = high - low - (h - l)
                if min(span) < 0.005:
                    continue
                if (
                    n == 0
                    and np.all(l[axes] >= low[axes])
                    and np.all(h[axes] <= high[axes])
                    and h[1] - l[1] + 0.004 <= high[1] - low[1]
                    and 0 <= l[1] - b[1] <= 0.004
                ):
                    yield (
                        support,
                        a,
                        b,
                        (low, high),
                        [init] + [x[-1] for x in track],
                        "measured",
                    )
                if receiver == "freezer" and (n == 0 or reserved or required):
                    from .freezer_routes import extra_offsets, raised_routes

                    centers = [np.zeros(3)]
                    if angle == 65:
                        for x in (0, -0.25, 0.25, -0.4, 0.4):
                            centers.append((low + high - l - h) / 2 + span * [x, 0, 0])
                    # Try accessible side and rear slots before extending the hinge.
                    if reserved or required:
                        from .reservations import freezer_offsets

                        for x, z in freezer_offsets(schedule.get("dense", False)):
                            centers.append((low + high - l - h) / 2 + span * [x, 0, z])
                    remaining = len(schedule["loads"])
                    if reserved or required:
                        centers.extend(
                            (low + high - l - h) / 2 + span * [x, 0, z]
                            for x, z in extra_offsets(required, remaining)
                        )
                    for center in centers:
                        target = end.copy()
                        target[3:7] = q
                        target[:3] += center
                        target[1] = end[1] + b[1] - l[1] + 0.004
                        if np.any(l[axes] + center[axes] < low[axes]) or np.any(
                            h[axes] + center[axes] > high[axes]
                        ):
                            continue
                        yield support, a, b, (low, high), [init, target], "direct"
                        if required and remaining <= 1:
                            if blocked_waypoint(p, body, fixed, target):
                                continue
                            for path in raised_routes(
                                init, end, target, low, high, l, h
                            ):
                                yield support, a, b, (low, high), path, "around"
                        for dx in (0, -0.12, -0.2):
                            at = target.copy()
                            at[0] += dx
                            at[1] += 0.025
                            entry = at.copy()
                            entry[2] = a[2] - 0.26
                            for depth in (1.3, 1.6):
                                near = np.array(init)
                                near[2] = a[2] - depth
                                far = entry.copy()
                                far[2] = near[2]
                                yield (
                                    support,
                                    a,
                                    b,
                                    (low, high),
                                    [init, near, far, entry, at, target],
                                    "around",
                                )
                if not dedicated and receiver not in (
                    "dishwasher",
                    "table",
                    "kitchen_counter",
                    "desk",
                    "cupboard",
                    "sink",
                    "dishrack",
                    "bed",
                    "oven",
                    "mousepad",
                    "washing_machine",
                ):
                    continue
                offsets = reserved_offsets(len(schedule["loads"])) + [
                    (0, 0),
                    (0.45, 0),
                    (-0.45, 0),
                    (0, 0.45),
                    (0, -0.45),
                ]
                if receiver == "table" and required:
                    offsets.extend(
                        (x, z)
                        for x in (-0.25, 0.25, -0.42, 0.42)
                        for z in (-0.24, 0.24, -0.42, 0.42)
                    )
                if receiver in ("washing_machine", "dishwasher") and (
                    reserved or required
                ):
                    offsets.extend(
                        (x, z)
                        for x in (-0.32, 0.32, -0.16, 0.16)
                        for z in (-0.32, 0.32, -0.16, 0.16)
                    )
                if schedule.get("cells"):
                    from .release_cells import free_centers

                    occupied = [p.getAABB(handle) for handle in fixed if handle != support]
                    offsets = free_centers(low, high, h - l, [*reserved, *occupied])
                for x, z in offsets:
                    target = end.copy()
                    target[3:7] = q
                    target[:3] += (low + high - l - h) / 2 + span * [x, 0, z]
                    target[1] = end[1] + b[1] - l[1] + 0.004
                    above = target.copy()
                    above[1] += 0.03
                    yield support, a, b, (low, high), [init, above, target], "slot"
                    for dh in (0.12, 0.28):
                        highpoint = above.copy()
                        highpoint[1] = max(above[1] + dh, init[1] + 0.08)
                        lift = np.array(init)
                        lift[1] = highpoint[1]
                        yield (
                            support,
                            a,
                            b,
                            (low, high),
                            [init, lift, highpoint, above, target],
                            "lift",
                        )
                    if "stack" in result:
                        from .laundry_insert import approaches

                        for path in approaches(p, dest, parts, shapes, bodies, init, target, a, b, h-l):
                            yield support, a, b, (low, high), path, "rack"
                    if receiver == "dishwasher":
                        # Enter from the observed open door side, above the tray lip.
                        for j, (other, _, _, _) in bodies.items():
                            if (
                                parts[j][0] != str(dest)
                                or parts[j][2] != "Collider"
                                or shapes[j][1] != "MOD_APP_Dishwasher_door_01"
                            ):
                                continue
                            center = np.mean(p.getAABB(other), axis=0)
                            axis = max(
                                (0, 2), key=lambda j: abs(center[j] - (a[j] + b[j]) / 2)
                            )
                            stage = above.copy()
                            stage[axis] = center[axis]
                            stage[1] += 0.205
                            bridge = above.copy()
                            bridge[1] = stage[1]
                            over = stage.copy()
                            over[1] = max(
                                init[1], stage[1], p.getAABB(other)[1][1] + 0.22
                            )
                            yield (
                                support,
                                a,
                                b,
                                (low, high),
                                [init, over, stage, bridge, above, target],
                                "rack",
                            )

    for angle in [50, 65] if receiver == "freezer" else [None]:
        if angle == 65:
            p.resetBasePositionAndOrientation(body, init[:3], init[3:7])
            if not extend(p, dest, parts, shapes, bodies, samples, result):
                result["extension_blocked"] = True
                break
        for support, a, b, bounds, route, mode in candidates():
            if any(
                np.linalg.norm(np.subtract(route[-1][:3], point)) < 0.035
                for point in schedule.get("exclude", [])
            ):
                continue
            trial = dict(result)
            if reserved:
                p.resetBasePositionAndOrientation(body, route[-1][:3], route[-1][3:7])
                if overlaps(np.asarray(p.getAABB(body)), reserved):
                    result.setdefault("blocker", "reserved grasp access")
                    continue
            if mode != "measured" and any(
                blocked_waypoint(p, body, fixed, waypoint)
                for waypoint in reversed(route[1:])
            ):
                result.setdefault("blocker", "obstructed waypoint")
                continue
            if not clear_path(p, body, fixed, rad, route, support, trial):
                result.setdefault("blocker", trial["blocker"])
                if trial["blocked_sample"] == 1:
                    return result
                continue
            final = route[-1]
            p.resetBasePositionAndOrientation(body, [0, 100, 0], [0, 0, 0, 1])
            drift = []
            slots = []
            for mass in (0.025, 0.1, 0.5):
                for mu in (0.2, 0.4, 0.8):
                    if dims is not None:
                        if not bottle.release(
                            p, dims, final, support, mass, mu, bounds, drift, slots
                        ):
                            break
                        continue
                    if not release_trial(
                        p,
                        shape,
                        final[:7],
                        support,
                        mass,
                        mu,
                        bounds=bounds,
                        drift=drift,
                        settled=slots,
                        convex_support=kind in ("mesh_hull", "convex"),
                    ):
                        break
                else:
                    continue
                break
            result["best_settled"] = max(result.get("best_settled", 0), len(slots))
            if len(slots) != 9 or max(drift) > 0.002:
                continue
            if any(overlaps(np.array(s["bounds"]), reserved) for s in slots):
                continue
            slot = slots[4]
            if any(
                np.max(abs(np.subtract(s["bounds"], slot["bounds"]))) > 0.002
                for s in slots
            ):
                continue
            if dedicated:
                cap = min(
                    (l[1], handle)
                    for handle, l, h in floors
                    if l[1] > b[1] + 0.01
                    and np.all(l[axes] <= a[axes])
                    and np.all(h[axes] >= b[axes])
                )
                trial.update(
                    **(
                        {"attachment": schedule["attachment"]}
                        if schedule.get("attachment")
                        else {}
                    ),
                    payload_id=i,
                    support_id=next(j for j, v in bodies.items() if v[0] == support),
                    ceiling_id=next(j for j, v in bodies.items() if v[0] == cap[1]),
                    ceiling_gap=float(cap[0] - max(s["bounds"][1][1] for s in slots)),
                )
            slot["kind"] = kind
            slot["compound"] = components
            slot["floor"] = [a.tolist(), b.tolist()]
            if dims is not None:
                trial.update(bottle_model=bottle.MODEL, mass_trials=len(drift))
            trial.pop("blocker", None)
            trial["support_part"] = (
                result["board"]["model"] if "board" in result else
                result["stack"]["model"] if "stack" in result else load_basket.MODEL
                if "basket" in result
                else next(parts[j][2] for j, v in bodies.items() if v[0] == support)
            )
            trial.update(
                inside=True,
                settled=9,
                drift=max(drift),
                slot=slot,
                route=mode,
                extension_deg=15 if angle == 65 else 0,
                waypoints=[list(x[:7]) for x in route],
            )
            return trial
    return result
