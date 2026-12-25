"""Plan reserved receiver space using the remaining source commands and live bodies."""

import numpy as np


def future(events, dest, subject):
    loads = []
    grabs = []
    for verb, args in events:
        if not args:
            continue
        if verb == "close" and args[0] == dest:
            break
        if verb == "grab":
            if args[0] == subject:
                break
            grabs.append(args[0])
        if verb in ("putback", "putin") and args[0] == dest:
            loads.append(args[-1])
    return {"loads": list(dict.fromkeys(loads)), "grabs": list(dict.fromkeys(grabs))}


def access(p, parts, bodies, schedule):
    ids = {s.rsplit("_", 1)[1] for s in schedule["grabs"]}
    return [
        np.asarray(p.getAABB(b))
        + np.array([[-0.035, -0.002, -0.035], [0.035, 0.10, 0.035]])
        for j, (b, *_) in bodies.items()
        if parts[j][0] in ids
    ]


def overlaps(box, reserved):
    return any(np.all(box[0] < h) and np.all(box[1] > l) for l, h in reserved)


def offsets(count):
    # Allocate along the perimeter first, keeping the centre accessible.
    if not count:
        return []
    grid = min(5, max(2, int(np.ceil(np.sqrt(count + 1)))))
    points = [
        (x, z)
        for x in np.linspace(-0.44, 0.44, grid)
        for z in np.linspace(-0.44, 0.44, grid)
    ]
    return sorted(points, key=lambda pair: -sum(x * x for x in pair))


def basin(p, dest, parts, shapes, bodies):
    # The sink owns the wetted mesh. Four separate counter colliders form the rim.
    sinks = [
        b
        for j, (b, _, _, kind) in bodies.items()
        if parts[j][0] == str(dest)
        and parts[j][2] == "Sink"
        and kind == "mesh"
        and shapes[j][1] == "PRE_FUR_Kitchen_counter_01_04"
    ]
    if len(sinks) != 1:
        return None
    floor = sinks[0]
    a, b = map(np.asarray, p.getAABB(floor))
    if not np.allclose(b - a, [0.68, 0.002, 0.36], atol=0.003):
        return None
    walls = {}
    for j, (other, pose, _, kind) in bodies.items():
        if parts[j][0] != "230" or kind != "box" or shapes[j][1] != "Collider 4":
            continue
        l, h = map(np.asarray, p.getAABB(other))
        if l[1] > a[1] or h[1] < b[1] + 0.15:
            continue
        for axis in (0, 2):
            across = 2 - axis
            if l[across] > a[across] or h[across] < b[across]:
                continue
            if 0 <= a[axis] - h[axis] < 0.04:
                walls[axis, -1] = j
            if 0 <= l[axis] - b[axis] < 0.04:
                walls[axis, 1] = j
    if len(set(walls.values())) != 4:
        return None
    return (floor, a, b), sorted(walls.values())


def rectangular_grid(blob, pose):
    """Verify all 100 two-triangle cells before merging coplanar internal seams."""
    import base64

    from scipy.spatial.transform import Rotation

    data = base64.b64decode(blob, validate=True)
    if (
        len(data) != 4 + 121 * 12 + 200 * 12
        or int.from_bytes(data[:4], "little") != 121
    ):
        return False
    points = np.frombuffer(data, "<f4", count=363, offset=4).reshape(-1, 3)
    faces = np.frombuffer(data, "<i4", offset=4 + 121 * 12).reshape(-1, 3)
    if np.min(faces) < 0 or np.max(faces) >= 121:
        return False
    if not np.allclose(points, points.round(), atol=1e-6, rtol=0) or not np.allclose(
        points[:, 1], 0
    ):
        return False
    world = Rotation.from_quat(pose[3:7]).as_matrix()
    if not np.allclose(abs(world), [[0, 0, 1], [0, 1, 0], [1, 0, 0]], atol=1e-6):
        return False
    coords = [tuple(x) for x in points[:, [0, 2]].round().astype(int)]
    cells = {}
    for face in faces:
        tri = {coords[i] for i in face}
        if len(tri) != 3:
            return False
        x, z = map(min, zip(*tri))
        if not (-5 <= x < 5 and -5 <= z < 5) or any(
            a > x + 1 or b > z + 1 for a, b in tri
        ):
            return False
        cells.setdefault((x, z), []).append(tri)
    if len(cells) != 100:
        return False
    for tris in cells.values():
        if len(tris) != 2:
            return False
        edge = tris[0] & tris[1]
        if len(edge) != 2 or any(len(set(c)) != 2 for c in zip(*edge)):
            return False
    return True


def welded_floor(p, bodies, shapes, floor):
    """Keep the original surface height and replace only interior triangle seams."""
    body, a, b = floor
    j = next(j for j, v in bodies.items() if v[0] == body)
    if not rectangular_grid(shapes[j][5], bodies[j][1]):
        return floor
    pose = bodies[j][1]
    center = np.array(pose[:3], dtype=float)
    half = np.array([5 * abs(pose[9]), 0.001, 5 * abs(pose[7])])
    if not np.allclose((a + b) / 2, center, atol=0.000001) or not np.allclose(
        (b - a)[[0, 2]] / 2, half[[0, 2]] + 0.001, atol=0.000001
    ):
        return floor
    center[1] -= half[1]
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half.tolist())
    new = p.createMultiBody(0, shape, basePosition=center.tolist())
    p.removeBody(body)
    bodies[j] = (
        new,
        (*center, 0, 0, 0, 1, 1, 1, 1),
        float(np.linalg.norm(half)),
        "welded",
    )
    return (new, center - half, center + half)


def freezer_offsets(dense=False):
    """Keep the original candidate order for the first pass."""
    if not dense:
        return [(x, z) for x in (-0.43, 0, 0.43) for z in (-0.42, 0.42)]
    return [
        (x, z)
        for x in (0, -0.2, 0.2, -0.33, 0.33, -0.43, 0.43)
        for z in (0, -0.22, 0.22, -0.33, 0.33, -0.42, 0.42)
    ]
