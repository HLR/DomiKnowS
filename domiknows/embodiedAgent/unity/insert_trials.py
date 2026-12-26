"""Calibrated insert experiments in the measured Unity coordinate system.

An insert can disqualify an obstructed candidate. A bench trial alone cannot
prove native actuation, article grade, or a complete operation.
"""

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import scan


def solid(client, pos, half, mass=0):
    shape = client.createCollisionShape(client.GEOM_BOX, halfExtents=half)
    return client.createMultiBody(mass, shape, basePosition=pos)


def dose(client, center, offset=0.0):
    """Measure captured mass from actual settled rigid parcels in an open cup."""
    x, y, z = center
    floor = solid(client, [x, y - 0.002, z], [0.045, 0.002, 0.04])
    walls = []
    for sign in (-1, 1):
        walls.append(
            solid(client, [x + sign * 0.043, y + 0.024, z], [0.002, 0.024, 0.04])
        )
        walls.append(
            solid(client, [x, y + 0.024, z + sign * 0.038], [0.041, 0.024, 0.002])
        )
    parcels = []
    client.setGravity(0, -9.81, 0)
    client.setTimeStep(1 / 960)
    # Five independently simulated one-gram test weights. Never a product rating.
    for i in range(5):
        h = solid(
            client, [x + offset + (i - 2) * 0.014, y + 0.065, z], [0.005] * 3, 0.001
        )
        client.changeDynamics(h, -1, lateralFriction=0.6, restitution=0)
        parcels.append(h)
    history = [[0, 5.0, 0.0, 0.0, 0.0]]
    for tick in range(1, 182):
        for _ in range(4):
            client.stepSimulation()
        captured = lost = 0.0
        for h in parcels:
            a, b = np.array(client.getAABB(h)) - center
            mass = 1000 * client.getDynamicsInfo(h, -1)[0]
            if (
                a[1] < -0.003
                or max(abs(a[0]), abs(b[0])) > 0.045
                or max(abs(a[2]), abs(b[2])) > 0.04
            ):
                lost += mass
            elif b[1] < 0.048 and client.getContactPoints(h, floor):
                captured += mass
        # The assay reports mass in flight separately from the empty source.
        history.append([tick, 0.0, captured, lost, round(5.0 - captured - lost, 8)])
    speed = max(np.linalg.norm(client.getBaseVelocity(h)[0]) for h in parcels)
    settled = [r[:4] for r in history[-20:]]
    return {
        "ticks": 181,
        "end": settled[-1],
        "max_speed": float(speed),
        "stable": bool(speed < 0.002 and all(r[2:] == [5.0, 0.0] for r in settled)),
        "spill": max(r[3] for r in history),
        "balance": all(
            abs(sum(s[1:]) - 5.0) < 1e-6 and min(s[1:]) >= 0 for s in history
        ),
        "samples": history,
    }


def boxes(data):
    parts, _, samples = data
    for part, desc in parts.items():
        if desc[4] != "False" or not samples[part]:
            continue
        measured = [
            samples.bounds[part, f]
            for f, _, kind, _ in samples[part]
            if kind == "pose" and (part, f) in samples.bounds
        ]
        if not measured:
            continue
        b = np.array(measured)
        low = b[:, :3].min(axis=0)
        high = b[:, 3:].max(axis=0)
        if np.all(high > low) and np.isfinite([low, high]).all():
            yield part, desc[0], desc[1], low, high


def sweep(client, fixture, box, environment):
    """Screen a candidate drawer or lid against swept world bounds, in metres."""
    low, high = box
    dims = high - low
    width = min(0.26, 0.8 * dims[0])
    length = min(0.18, 0.7 * dims[2])
    if width < 0.035 or length < 0.025:
        raise ValueError("Insufficient mounting area")
    sliding = fixture in ("nightstand", "desk", "washing_machine")
    base = (low + high) / 2
    base[1] = high[1] + 0.008
    base[2] -= length / 2
    thickness = 0.006
    moving = solid(client, base, [width / 2, thickness, length / 2])
    obstacles = {}
    for part, name, a, b in environment:
        if np.any(b < low - 0.4) or np.any(a > high + 0.4):
            continue
        obstacles[solid(client, (a + b) / 2, (b - a) / 2)] = (part, name)
    hits = set()
    steps = 180
    for tick in range(steps + 1):
        fraction = tick / steps
        theta = 0 if sliding else math.pi / 2 * fraction
        pos = base + np.array(
            [
                0,
                length / 2 * math.sin(theta),
                0.18 * fraction if sliding else length / 2 * math.cos(theta),
            ]
        )
        client.resetBasePositionAndOrientation(
            moving, pos, client.getQuaternionFromEuler([-theta, 0, 0])
        )
        lower, upper = np.array(client.getAABB(moving))
        for other in client.getOverlappingObjects(lower - 0.002, upper + 0.002) or ():
            h = other[0]
            if h in obstacles and client.getClosestPoints(moving, h, 0.002):
                hits.add(obstacles[h])
    return {
        "motion": "slide" if sliding else "hinge",
        "samples": steps + 1,
        "dimensions": [float(width), 2 * thickness, float(length)],
        "overlaps": sorted(hits),
    }


def experiment(client, folder, row):
    fixture = row["command"].split("<")[1].split(">")[0]
    owner = str(row["owner"])
    base = (
        folder / "batch/virtualhome/detail" / (row["plan"] + "-op" + str(row["index"]))
    )
    path = base.with_suffix(".tsv.gz")
    report = {
        "fixture": fixture,
        "owner": owner,
        "plan": row["plan"],
        "index": row["index"],
        "diagnostic_only": True,
        "reset": row.get("reset"),
        "audit": row.get("audit"),
    }
    if not path.exists():
        return dict(report, blocker="No tracked receiver")
    if sha256(base.with_suffix(".audit").read_bytes()).hexdigest() != row["audit"]:
        raise ValueError("Mismatched fixture audit")
    data = scan.load(path)
    if not data:
        return dict(report, blocker="Incomplete motion")
    report["trace"] = sha256(path.read_bytes()).hexdigest()
    all_boxes = list(boxes(data))
    owned = [(i, name, a, b) for i, obj, name, a, b in all_boxes if obj == owner]
    if not owned:
        return dict(report, blocker="No measured owner bounds")
    part, name, a, b = max(owned, key=lambda item: np.prod(item[3] - item[2]))
    report.update(anchor=part, mesh=name, box=[a.tolist(), b.tolist()])
    environment = [(i, n, l, h) for i, _, n, l, h in all_boxes if i != part]
    if fixture in ("coffe_maker", "desk", "nightstand", "mail", "washing_machine"):
        client.resetSimulation()
        try:
            report["sweep"] = sweep(client, fixture, (a, b), environment)
        except ValueError as exc:
            report["blocker"] = str(exc)
    if fixture in ("dishwasher", "washing_machine", "coffe_maker"):
        center = (a + b) / 2
        center[1] = b[1] + 0.008
        report["port"] = center.tolist()
        report["component"] = {
            "dishwasher": "detergentdispenser",
            "washing_machine": "detergentdrawer",
            "coffe_maker": "filterbasket",
        }[fixture]
        report["port_conflicts"] = [
            i
            for i, _, l, h in environment
            if np.all(l < center + [0.047, 0.09, 0.042])
            and np.all(h > center - [0.047, 0.006, 0.042])
        ]
        trials = []
        for offset in (-0.004, 0, 0.004):
            client.resetSimulation()
            trials.append(dose(client, center, offset))
        report["doses"] = trials
    if fixture == "toilet":
        report["intersection_frames"] = [
            f for f, _, hits in row.get("surface", {}).get("samples", []) if hits
        ]
    return report


def run(folder):
    import pybullet
    from pybullet_utils.bullet_client import BulletClient

    client = BulletClient(connection_mode=pybullet.DIRECT)
    try:
        with (folder / "insert-trials.jsonl").open("w") as log:
            for row in map(
                json.loads, (folder / "asset-trials.jsonl").read_text().splitlines()
            ):
                if row["source"] == "detail":
                    print(
                        json.dumps(experiment(client, folder, row), allow_nan=False),
                        file=log,
                    )
    finally:
        client.disconnect()


if __name__ == "__main__":
    run(Path.cwd())
