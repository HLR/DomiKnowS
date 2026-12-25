"""Calibrated removable laundry basket. This models loading only."""

import math

import numpy as np

from .appliance_bindings import component_evidence, matches, model

TRAY = "MOD_APP_Dishwasher_tray_01"
MODEL = "octagonal-load-basket-v1"
RADII = (0.327, 0.30, 0.275, 0.25)


def identify(pair, subject, destination, data, reset=None):
    requirement = model(pair)
    if not requirement or requirement[0] != "drum":
        from .appliance_bindings import compartment

        return compartment(pair, subject, destination, data, reset)
    parts, shapes, _ = data
    labels = [
        (parts[j][2], shapes[j][1])
        for j in shapes
        if parts[j][0] == subject and parts[j][4] == "False" and shapes[j][4] != "empty"
    ]
    if not labels or not any(
        matches(name, requirement[1]) or matches(name, requirement[1] + "folded")
        for names in labels
        for name in names
    ):
        raise ValueError("Unverified article material: " + requirement[1])
    try:
        return component_evidence(pair, subject, destination, data)
    except ValueError:
        if (
            sum(
                parts[j][0] == destination
                and parts[j][4] == "False"
                and shapes[j][1] == TRAY
                and shapes[j][4] == "box"
                for j in shapes
            )
            != 5
        ):
            raise
        return {"component": "drum", "article": requirement[1], "insert": MODEL}


def install(p, dest, parts, shapes, bodies, fixed):
    trays = [
        v[0]
        for j, v in bodies.items()
        if parts[j][0] == str(dest) and shapes[j][1] == TRAY and v[3] == "box"
    ]
    floors = []
    for b in trays:
        lo, hi = map(np.asarray, p.getAABB(b))
        if hi[1] - lo[1] < 0.02 and min((hi - lo)[[0, 2]]) > 0.72:
            floors.append((b, lo, hi))
    if len(trays) != 5 or len(floors) != 1:
        raise ValueError("Unbound basket mount")
    mount, lo, hi = floors[0]
    center = (lo + hi) / 2
    center[1] = hi[1] + 0.003
    # The octagon is inscribed in the clear tray aperture. Keep all original solids.
    for radius in RADII:
        candidate = _fit(p, fixed, mount, center, radius)
        if candidate is not None:
            return candidate
    raise ValueError("Basket interferes with scene")


def _fit(p, fixed, mount, center, radius):
    half = radius * math.tan(math.pi / 8)
    vertices = [
        [
            radius * math.cos(a) / math.cos(math.pi / 8),
            y,
            radius * math.sin(a) / math.cos(math.pi / 8),
        ]
        for i in range(8)
        for a in [(i + 0.5) * math.pi / 4]
        for y in (-0.003, 0.003)
    ]
    floor = p.createMultiBody(
        0,
        p.createCollisionShape(p.GEOM_MESH, vertices=vertices),
        basePosition=center.tolist(),
    )
    walls = []
    for i in range(8):
        a = i * math.pi / 4
        pos = center + np.array(
            [(radius + 0.003) * math.cos(a), 0.103, (radius + 0.003) * math.sin(a)]
        )
        wall = p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.003, 0.1, half + 0.003]),
            basePosition=pos.tolist(),
            baseOrientation=p.getQuaternionFromEuler([0, -a, 0]),
        )
        walls.append(wall)
    for handle in [floor, *walls]:
        for obstacle in fixed:
            if obstacle == mount and handle == floor:
                continue
            if p.getClosestPoints(handle, obstacle, 0.001):
                for body in [floor, *walls]:
                    p.removeBody(body)
                return None
    if not p.getClosestPoints(floor, mount, 0.0011):
        raise ValueError("Basket has no support")
    fixed.update({handle: MODEL for handle in [floor, *walls]})
    a, b = map(np.asarray, p.getAABB(floor))
    return (floor, a, b), {
        "model": MODEL,
        "mount": TRAY,
        "walls": len(walls),
        "radius": radius,
        "center": center.tolist(),
    }


def verified(t):
    m = t.get("basket") or {}
    if (
        m.get("model") != MODEL
        or m.get("mount") != TRAY
        or m.get("walls") != 8
        or m.get("radius") not in RADII
        or t.get("support_part") != MODEL
    ):
        return False
    center = np.asarray(m.get("center", []))
    bounds = np.asarray(t["slot"]["bounds"])
    if center.shape != (3,) or not np.isfinite(center).all() or bounds.shape != (2, 3):
        return False
    if not center[1] <= bounds[0, 1] < bounds[1, 1] <= center[1] + 0.203:
        return False
    return all(
        (x - center[0]) * math.cos(i * math.pi / 4)
        + (z - center[2]) * math.sin(i * math.pi / 4)
        < m["radius"]
        for x in bounds[:, 0]
        for z in bounds[:, 2]
        for i in range(8)
    )
