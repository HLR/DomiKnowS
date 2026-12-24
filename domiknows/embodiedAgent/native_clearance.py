"""Planning-only separation tests using MuJoCo collision vertices at the saved poses."""
from functools import lru_cache
from itertools import permutations
import numpy as np

from .placement import GAP, CORNERS

ANGLES = np.arange(16)*np.pi/16
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)))


@lru_cache(maxsize=2)
def load_hulls(path):
    with np.load(path, allow_pickle=False) as archive:
        if archive["mujoco"].item() != "3.2.2":
            raise ValueError("Unexpected MuJoCo hull version")
        return {key: (archive[key], archive[key+":sizes"], archive[key+":digest"].item())
                for key in archive.files if key.endswith(".xml")}


def geometry(body, hulls):
    record = hulls.get(body.path)
    if not record or record[2] != body.asset.get("xml_sha256"):
        return None
    points, sizes, _ = record
    if not (np.allclose([points.min(0), points.max(0)], body.asset["bounds"], atol=1e-7, rtol=0)
            and sizes.sum() == len(points) and np.all(sizes > 0)):
        return None
    return points, np.cumsum(sizes)-sizes


def project(points, starts):
    # Every interval encloses an entire native convex geom. A separating
    # direction proves clearance. Lack of separation is inconclusive.
    dots = points[:, :2] @ DIRECTIONS
    return np.minimum.reduceat(dots, starts, axis=0), np.maximum.reduceat(dots, starts, axis=0)


def obstacles(scene, source, target, reserved, hulls):
    rec = scene.bodies[target]
    blocks = []
    for name, body in scene.bodies.items():
        if name in (source, target) or name in reserved:
            continue
        if body.kind in ("Table", "Counter") and body.position[2] < rec.position[2]:
            continue
        geo = geometry(body, hulls)
        if geo is None or "slide" in body.asset:
            world, starts = body.corners, np.array([0])
        else:
            points, starts = geo
            world = points @ body.axes.T + body.position
        local = (world-rec.position) @ rec.axes
        blocks.append((*project(local, starts), np.maximum.reduceat(local[:, 2], starts)))
    for name, (destination, center, half) in reserved.items():
        if name == source:
            continue
        if target != destination:
            return None
        footprint = center + CORNERS[:, :2]*half
        blocks.append((*project(footprint, [0]), np.array([np.inf])))
    if not blocks:
        return np.empty((0, 16)), np.empty((0, 16)), np.empty(0)
    return tuple(np.concatenate(x) for x in zip(*blocks))


def flower_slot(obj, receiver, vertices, starts, blocks):
    low, high, top = blocks
    if not np.isfinite(top).all():
        return None
    rim = receiver.asset["bounds"][1][2]
    throat = receiver.asset.get("throat", dict(center=[0, 0], radius=receiver.asset["opening"]))
    center = np.asarray(throat["center"])
    for key in ("stem", "angled_stem"):
        stem = obj.asset.get(key)
        if not stem or stem[0]+GAP >= throat["radius"]:
            continue
        axis, offset = np.asarray(stem[2:])
        u = np.eye(3)[np.argmin(abs(axis))]
        u = np.cross(axis, u)
        u /= np.linalg.norm(u)
        xy = (vertices-offset) @ np.stack((u, np.cross(axis, u))).T
        height = vertices @ axis
        bottom = np.minimum.reduceat(height, starts) - height.min() + rim - .05
        # The whole final 50 mm descent is clear when each pair is
        # separated laterally or the moving piece stays above the obstacle.
        slack = throat["radius"]-stem[0]-GAP
        extent = stem[1]+slack+GAP
        relevant = (top >= bottom.min()-GAP) & np.all(
            (low <= center@DIRECTIONS+extent) & (high >= center@DIRECTIONS-extent), axis=1)
        a, b = np.where(bottom[:, None] <= top[relevant]+GAP)
        left, right = low[relevant][b], high[relevant][b]
        # The stem may move off center only within the proven open disk.
        shifts = np.vstack((np.zeros(2), .99*slack*DIRECTIONS.T, -.99*slack*DIRECTIONS.T))
        for angle in np.arange(24)*np.pi/12:
            c, s = np.cos(angle), np.sin(angle)
            lo, hi = project(xy @ np.array([[c, s], [-s, c]])+center, starts)
            forward, backward = left-hi[a]-GAP, right-lo[a]+GAP
            possible = np.all((forward <= slack) & (backward >= -slack), axis=1)
            if not possible.any():
                return center, np.full(2, stem[1])
            forward, backward = forward[possible], backward[possible]
            for shift in shifts:
                delta = shift @ DIRECTIONS
                if np.all(np.any((delta < forward) | (delta > backward), axis=1)):
                    return center+shift, np.full(2, stem[1])
    return None


def support_candidates(receiver, size, points):
    asset = receiver.asset
    if receiver.kind == "CommonContainer":
        if "solids" not in asset:
            return
        solids = np.asarray(asset["solids"])
        floor = solids[:, 1, 2].min()
        walls = solids[solids[:, 1, 2] > floor+GAP]
        if len(walls) != 4 or size[2]/2+GAP >= walls[:, 1, 2].min()-floor:
            return
        inner = np.maximum(walls[:, 0, :2], -walls[:, 1, :2])
        limits = np.where(inner > 0, inner, np.inf).min(0)
    elif asset.get("disc"):
        low, high = np.asarray(asset["bounds"])
        limits = np.full(2, min(asset["disc"], *(-low[:2]), *high[:2]))
    else:
        limits = np.asarray(asset["half"])
    span = limits-size[:2]/2-GAP
    if np.any(span < 0) or not np.isfinite(span).all():
        return
    grid = np.linspace(-1, 1, 17)
    locations = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)*span
    if asset.get("disc"):
        # Inscribed regular polygon. All vertex projections stay inside.
        dots = points[:, :2] @ DIRECTIONS
        limit = (limits[0]-GAP)*np.cos(np.pi/32)
        shifts = locations @ DIRECTIONS
        locations = locations[np.all((shifts+dots.max(0) < limit) & (shifts+dots.min(0) > -limit), axis=1)]
    yield from locations


def native_slot(scene, source, target, action, reserved, hulls):
    obj, rec = scene.bodies[source], scene.bodies[target]
    kind = obj.kind, rec.kind
    if kind not in {("Toy", "CommonContainer"), ("Fruit", "Plate"), ("Ingredient", "Plate"),
                    ("Hammer", "Counter"), ("CommonGraspedEntity", "Vase")}:
        return None
    if action != ("insert" if rec.kind == "Vase" else "place"):
        return None
    up = rec.axes[2, 2]
    if up <= 0 or (rec.kind in ("Vase", "Counter") and up < .995):
        return None
    geo = geometry(obj, hulls)
    blocks = obstacles(scene, source, target, reserved, hulls)
    if not geo or blocks is None or target in reserved or source == target:
        return None
    vertices, starts = geo
    if rec.kind == "Vase":
        slot = flower_slot(obj, rec, vertices, starts, blocks)
        if slot is None and not reserved:
            from .insertion import axial_slot
            return axial_slot(scene, source, target, hulls)
        return slot
    low, high, _ = blocks
    frames = [np.eye(3)]
    if obj.asset.get("rotated"):
        frames.append(np.asarray(obj.asset["rotated"]["axes"]))
    for frame in frames:
        for perm in permutations(range(3)):
            if obj.kind == "Hammer" and perm[2] == 1:
                continue
            axes = frame[:, perm].copy()
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            base = vertices @ axes
            for angle in np.arange(32)*np.pi/16:
                c, s = np.cos(angle), np.sin(angle)
                points = base @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
                size = np.ptp(points, axis=0)
                if np.any(np.abs(rec.axes[2, :2])*size[2]/up + 2*GAP >= size[:2]):
                    continue
                points -= (points.max(0)+points.min(0))/2
                lo, hi = project(points, [0])
                # Keep the entire footprint clear of every prior reservation.
                locations = list(support_candidates(rec, size, points))
                if not locations:
                    continue
                locations = np.asarray(locations)
                shifts = locations @ DIRECTIONS
                active = np.ones(len(shifts), dtype=bool)
                for left, right in zip(low, high):
                    active &= np.any((shifts+hi+GAP < left) | (shifts+lo > right+GAP), axis=1)
                    if not active.any():
                        break
                if active.any():
                    return locations[active][0], size[:2]/2
    if rec.kind == "Plate":
        from .insertion import rim_slot
        return rim_slot(rec, vertices, blocks, hulls)
    if rec.kind == "CommonContainer":
        from .insertion import tilted_box_slot
        return tilted_box_slot(rec, vertices, blocks)
    return None

