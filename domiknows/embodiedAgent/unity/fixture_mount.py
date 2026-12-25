"""Audit an installed dishwasher against the observed reset and solid geometry."""

import numpy as np

from .geometry import solid


def family(reset, root):
    ids = {n["id"] for n in reset["nodes"]}
    if root not in ids:
        return None
    children = {root}
    while True:
        add = {
            e["from_id"]
            for e in reset["edges"]
            if e["to_id"] in children and e["relation_type"] in ("INSIDE", "ON")
        } - children
        if not add:
            return children
        if not add <= ids:
            return None
        children.update(add)


def inspect_mount(p, data, reset, owner, repair, audit):
    """Only stale, non-participating expansion IDs may be absent from a move."""
    members = family(reset, int(owner))
    if not members or not data:
        return False
    parts, shapes, samples = data
    layout = repair["layout"]
    logs = audit.splitlines()
    missing = {int(x.split("\t")[1]) for x in logs if x.startswith("fixture-absent\t")}
    if layout:
        if (
            str(layout[0]) != owner
            or set(layout) - missing != members
            or missing
            & (
                {n["id"] for n in reset["nodes"]}
                | {int(x[0]) for x in parts.values() if x[0].isdigit()}
            )
            or sum(s.startswith("fixture-placement\t") for s in logs) != 1
        ):
            return False
    elif missing or any(s.startswith("fixture-placement") for s in logs):
        return False
    p.resetSimulation()
    bodies = {}
    bases = []
    observed = set()
    for j, part in parts.items():
        if part[4] != "False" or not samples[j] or samples[j][0][2] == "disabled":
            continue
        pose = samples[j][0][-1]
        shape = solid(p, shapes[j][4:], np.asarray(pose[7:]))
        if not shape:
            if shapes[j][4] == "empty":
                continue
            from .scan import static_envelope

            box = static_envelope(samples.bounds.get((j, samples[j][0][0])))
            if not box or part[0] == owner:
                return False
            center, half = box
            b = p.createMultiBody(
                0,
                p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
                basePosition=center,
            )
        else:
            b = p.createMultiBody(
                0, shape[0], basePosition=pose[:3], baseOrientation=pose[3:7]
            )
        bodies[b] = part
        observed.add(part[0])
        if part[0] == owner and part[2] == "GameObject":
            if any(
                r[2] == "disabled" or not np.allclose(r[-1], pose, atol=1e-5, rtol=0)
                for r in samples[j]
            ):
                return False
            bases.append(b)
    if len(bases) != 1 or not {str(x) for x in members} <= observed:
        return False
    supported = False
    for b, part in bodies.items():
        if part[0] != owner:
            continue
        lo, hi = map(np.asarray, p.getAABB(b))
        for other, _ in p.getOverlappingObjects(lo - 0.003, hi + 0.003) or []:
            target = bodies[other]
            if target[0] == owner:
                continue
            hits = p.getClosestPoints(b, other, 0.002)
            for hit in hits:
                if b == bases[0] and target[1] == "floor" and hit[7][1] > 0.99:
                    supported |= -0.001 <= hit[8] <= 0.001
                if hit[8] < -0.001:
                    return False
    return bool(supported)
