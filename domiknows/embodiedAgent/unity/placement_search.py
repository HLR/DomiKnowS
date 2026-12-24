"""Screen reconstructed dishwasher offsets on captured meshes and conservative collider bounds.

The table is asset 226 in these legacy kitchen captures. Obstacle bounds include
supports and the avatar at reset. A candidate always needs a new controller run.
"""

import base64
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def body(mesh, m):
    import fcl

    v, tri = mesh
    points = v @ m[:, :3].T + m[:, 3]
    b = fcl.BVHModel()
    b.beginModel(len(tri), len(v))
    b.addSubModel(np.ascontiguousarray(points), tri)
    b.endModel()
    return fcl.CollisionObject(b), points


def score(a, b):
    import fcl

    cr = fcl.CollisionResult()
    n = fcl.collide(
        a, b, fcl.CollisionRequest(num_max_contacts=1000, enable_contact=True), cr
    )
    if n:
        points = np.array([v.pos for v in cr.contacts])
        return {
            "triangles": n,
            "lo": points.min(axis=0).tolist(),
            "hi": points.max(axis=0).tolist(),
        }
    return {
        "triangles": 0,
        "distance": fcl.distance(a, b, fcl.DistanceRequest(), fcl.DistanceResult()),
    }


def search(d, jobs, k):
    z = [r for r in jobs if r["plan"] == k]
    table = door = None
    frames = []
    tb = None
    native = collections.defaultdict(list)
    parts = {}
    action = -1
    bounds = {}
    initial = True
    trace = d / (k + "-dish.tsv.gz")
    with gzip.open(trace, "rt") as f:
        for line in f:
            t, *a = line.strip().split("\t")
            if t == "tick":
                initial = False
            if t == "bounds" and (initial or parts[a[0]][1] == "dishwasher"):
                x = np.array(a[1:], float).reshape(2, 3)
                if a[0] in bounds:
                    b = bounds[a[0]]
                    x = np.array([np.minimum(b[0], x[0]), np.maximum(b[1], x[1])])
                bounds[a[0]] = x
            if t == "action":
                action = int(a[0])
            if t == "part":
                parts[a[0]] = a[1:]
            if (
                t == "overlap"
                and a[0] in parts
                and a[1] in parts
                and {parts[a[0]][1], parts[a[1]][1]} == {"dishwasher", "table"}
            ):
                native[action].append(float(a[2]))
            if t == "surface" and (a[1] == "226" or "dishwasher_door" in a[3].lower()):
                raw = base64.b64decode(a[5])
                n = int.from_bytes(raw[:4], "little")
                mesh = (
                    np.frombuffer(raw, "<f4", count=3 * n, offset=4)
                    .reshape(-1, 3)
                    .astype(float),
                    np.frombuffer(raw, "<i4", offset=4 + 12 * n).reshape(-1, 3).copy(),
                )
                if a[1] == "226":
                    table = a[0]
                    tm = mesh
                else:
                    door = a[0]
                    dm = mesh
            if t == "matrix" and a[0] in [door, table]:
                m = np.array(a[3:], float).reshape(3, 4)
                if a[0] == table:
                    tb, _tv = body(tm, m)
                else:
                    frames.append((int(a[1]), int(a[2]), m))
    if door is None or table is None or tb is None or not frames:
        raise ValueError("Missing dishwasher geometry")
    moving = [
        b
        for i, b in bounds.items()
        if parts[i][1] == "dishwasher" and parts[i][4] == "False"
    ]
    obstacles = [
        (parts[i][1], b)
        for i, b in bounds.items()
        if parts[i][1] != "dishwasher" and parts[i][4] == "False"
    ]
    if not moving or not obstacles:
        raise ValueError("Missing surrounding colliders")
    boxes = np.array([b for _, b in obstacles])
    for job in z:
        steps = [m for tick, ix, m in frames if ix == job["index"]]
        if not steps:
            raise ValueError("No motion for " + k)
        tests = []
        for dx in (0, 0.30, 0.35, 0.40, 0.45, 0.5, 0.6, 0.7, 0.8):
            delta = np.array([-dx, 0.0, 0.0])
            blockers = set()
            for b in moving:
                overlap = np.minimum(b[1] + delta, boxes[:, 1]) - np.maximum(
                    b[0] + delta, boxes[:, 0]
                )
                blockers.update(
                    obstacles[i][0]
                    for i in np.flatnonzero((overlap > -0.001).all(axis=1))
                )
            hits = 0
            gap = float("inf")
            for m in steps:
                pose = m.copy()
                pose[:, 3] += delta
                db, _ = body(dm, pose)
                result = score(db, tb)
                hits += int(result["triangles"] > 0)
                gap = min(gap, result.get("distance", 0.0))
            tests.append(
                {
                    "dx_m": -dx,
                    "intersections": hits,
                    "min_distance_m": gap,
                    "possible_obstacles": sorted(blockers),
                }
            )
        yield dict(
            job,
            source_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            peak_native_overlap_m=max(native[job["index"]], default=None),
            samples=len(steps),
            tests=tests,
            diagnostic_only=True,
        )


if __name__ == "__main__":
    with open(sys.argv[2]) as source:
        jobs = json.load(source)
    for key in sorted({r["plan"] for r in jobs}):
        for row in search(Path(sys.argv[1]), jobs, key):
            print(json.dumps(row, allow_nan=False), flush=True)
