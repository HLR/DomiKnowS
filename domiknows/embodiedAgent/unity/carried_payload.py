"""Conservative motion envelopes for an independently held second article."""

import numpy as np

from .geometry import solid, travel


def held_others(row):
    held = set()
    for action, args in row["events"]:
        if action == "grab":
            held.add(args[0])
        elif action in {"drop", "putback", "putin", "puton", "release"} and args:
            held.discard(args[-1])
    held.discard(row.get("subject"))
    return {x.rsplit("_", 1)[1] for x in held}


def swept_obstacle(p, owner, fields, before, updates):
    """Cover every relative timing of the two trajectories, including release."""
    if (
        not before
        or not updates
        or not fields
        or fields[0] not in {"box", "mesh", "convex", "sphere", "capsule"}
    ):
        return None
    rows = [before[-1], *updates]
    if any(r[2] != "disabled" for r in rows):
        return None
    start = rows[0][3]
    # A rotating concave mesh must contribute its complete outer hull to
    # the second-hand obstacle, including motion between captured frames.
    if fields[0] == "mesh":
        fields = ["convex", fields[1]]
    shape = solid(p, fields, np.asarray(start[7:]))
    if not shape:
        return None
    test = p.createMultiBody(0, shape[0])
    bounds = []
    step = 0.0
    prev = start
    try:
        for _, _, _, pose in rows:
            if not np.allclose(pose[7:], start[7:], atol=1e-6):
                return None
            step = max(step, travel(prev, pose, shape[1]))
            p.resetBasePositionAndOrientation(test, pose[:3], pose[3:7])
            bounds.append(p.getAABB(test))
            prev = pose
    finally:
        p.removeBody(test)
    box = np.asarray(bounds)
    if not np.isfinite(box).all() or not np.isfinite(step):
        return None
    lo = box[:, 0].min(axis=0) - step - 0.001
    hi = box[:, 1].max(axis=0) + step + 0.001
    center = (lo + hi) / 2
    half = (hi - lo) / 2
    shape_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half.tolist())
    body = p.createMultiBody(0, shape_id, basePosition=center.tolist())
    return (
        (body, (*center, 0, 0, 0, 1, 1, 1, 1), float(np.linalg.norm(half)), "swept"),
        {
            "owner": owner,
            "samples": len(rows),
            "step": step,
            "lower": lo.tolist(),
            "upper": hi.tolist(),
        },
    )


def complete(row, result):
    evidence = result.get("held_envelopes", [])
    held = held_others(row)
    if len(evidence) != len(held) or {e["owner"] for e in evidence} != held:
        return False
    for e in evidence:
        if e.get("mode") == "locked":
            if (
                row.get("source") != "checkpoint"
                or e.get("padding") != 0.10
                or e.get("step", 1) > 0.001
                or e.get("samples") != 2
                or e["owner"] not in row.get("checkpoint", {}).get("other_grasps", [])
            ):
                return False
        elif row.get("source") == "checkpoint":
            return False
        box = np.asarray([e["lower"], e["upper"]])
        if (
            box.shape != (2, 3)
            or not np.isfinite(box).all()
            or np.any(box[1] <= box[0])
            or e["samples"] < 2
            or not np.isfinite(e["step"])
            or e["step"] < 0
        ):
            return False
    return True
