"""Conservative placement witnesses for a symbolic VLABench plan.

All lengths are metres. A witness describes an available placement, not
a measured release, reachable trajectory, stable grasp or dispatch credential.
"""
from dataclasses import dataclass
from itertools import product
from math import hypot

import numpy as np

from .simulator import finite_vector


GAP = .002
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def rotation(quat):
    w, x, y, z = np.asarray(quat)/hypot(*quat)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass
class Body:
    kind: str
    asset: dict
    position: np.ndarray
    axes: np.ndarray
    corners: np.ndarray
    path: str = None


def bind_scene(metadata, classes, catalog):
    """Require a complete, unambiguous collision inventory and saved poses."""
    scene = {}
    for row in metadata.get("geometry") or ():
        if not isinstance(row, (tuple, list)) or len(row) != 5:
            return None
        name, kind, path, position, quat = row
        if not isinstance(name, str) or not (path is None or isinstance(path, str)):
            return None
        asset = catalog["assets"].get(path)
        if kind == "CardHolder" and path is None:
            # Three boxes built by native CardHolder._build with default arguments.
            asset = {"kind": kind, "bounds": [[-.035, -.02, -.006], [.035, .02, .03]]}
        if (not asset or asset["kind"] != kind or classes.get(name) != kind or name in scene
                or not finite_vector(position, 3) or not finite_vector(quat, 4)
                or abs(hypot(*quat)-1) > 1e-4):
            return None
        axes = rotation(quat)
        low, high = np.asarray(asset["bounds"])
        if "slide" in asset:
            # Cover the full joint travel in either direction from reset.
            travel = np.abs(asset["slide"])
            low, high = low-travel, high+travel
        corners = ((low+high)/2 + CORNERS*(high-low)/2) @ axes.T + position
        scene[name] = Body(kind, asset, np.asarray(position), axes, corners, path)
    # The loader also indexes the room label as an entity. It has no
    # component pose or asset. Other unbound entities invalidate the scene.
    expected = set(classes)
    room = metadata.get("room_name")
    if isinstance(room, str) and classes.get(room) is None:
        expected.discard(room)
    if not scene or set(scene) != expected:
        return None
    return PlacementScene(scene, metadata.get("pockets", {}))


def intersects(low, high, center, half):
    return np.all(low[:2] < center+half+GAP) and np.all(high[:2] > center-half-GAP)


def free(center, half, obstacles):
    return not any(intersects(low, high, center, half) for low, high in obstacles)


def support_slot(asset, half, obstacles, *, gravity_offset=None):
    """Try axis-aligned slots, keeping the whole footprint inside the support."""
    disc = asset.get("disc")
    if disc:
        low, high = np.asarray(asset["bounds"])
        disc = min(disc, *(-low[:2]), *high[:2])
        if disc <= 0:
            return None
    limit = np.full(2, disc) if disc else np.asarray(asset["half"])
    for size in (half, half[::-1]):
        if gravity_offset is not None and np.any(gravity_offset+GAP >= size):
            continue
        span = limit-size-GAP
        if min(span) <= 0:
            continue
        # Try boundary rows first so the next object can use the opposite side.
        grid = np.linspace(-1, 1, 9)
        points = np.array(list(product(grid, repeat=2)))*span
        if disc:
            points = points[np.linalg.norm(np.abs(points)+size, axis=1) < disc-GAP]
        # Also try slots tangent to obstacle boundaries. A uniform grid
        # alone can skip a narrow free interval between two occupied areas.
        for point in points:
            if free(point, size, obstacles):
                return point, size
        if obstacles:
            boundaries = [np.zeros(2), -span, span]
            for lo, hi in obstacles:
                boundaries.extend([lo[:2]-size-GAP-1e-8, hi[:2]+size+GAP+1e-8])
            for xy in product(*[np.unique(x[np.abs(x) <= s]) for x, s in zip(np.array(boundaries).T, span)]):
                point = np.asarray(xy)
                if disc and np.linalg.norm(np.abs(point)+size) >= disc-GAP:
                    continue
                if free(point, size, obstacles):
                    return point, size
    return None


def clear_flower(parts, center, bottom, obstacles):
    """Try spins about the stem axis, checking individual petals and leaves."""
    # A previous reservation has only a footprint. Without a height bound
    # we cannot establish that the new bloom clears it.
    if any(len(high) < 3 for _, high in obstacles):
        return False
    for angle in np.arange(24)*np.pi/12:
        c, s = np.cos(angle), np.sin(angle)
        rotation_xy = np.array([[c, -s], [s, c]])
        for lo, hi in np.asarray(parts):
            point = center + rotation_xy @ ((lo[:2]+hi[:2])/2)
            half = np.abs(rotation_xy) @ ((hi[:2]-lo[:2])/2)
            if any(high[2]+GAP >= bottom+lo[2] and intersects(low, high, point, half)
                   for low, high in obstacles):
                break
        else:
            return True
    return False


def insertion_clear(asset, stem, center, bottom, obstacles):
    """Bound the downward sweep of the stem and bloom separately by height."""
    nearby = []
    for low, high in obstacles:
        if len(high) < 3:
            return False
        if high[2] < bottom-GAP:
            continue
        distance = np.linalg.norm(np.maximum(0, np.maximum(low[:2]-center, center-high[:2])))
        if distance <= stem[1]+GAP:
            nearby.append((high[2], distance))
    if not nearby:
        return True
    if not asset.get("parts") or len(stem) != 4:
        return False
    axis, offset = np.asarray(stem[2:])
    low, high = np.asarray(asset["parts"]).transpose(1, 0, 2)
    corners = np.where(CORNERS > 0, high[:, None], low[:, None])
    heights = corners @ axis
    # Each box encloses a nonempty piece. Its upper face in the
    # insertion direction bounds the lowest possible tip from above.
    tip_upper = heights.max(axis=1).min()
    lowest = bottom + heights.min(axis=1) - tip_upper
    radial = corners - heights[..., None]*axis - offset
    radii = np.linalg.norm(radial, axis=2).max(axis=1)
    # A piece can pass an obstacle when its entire sweep stays above
    # the obstacle, or when their horizontal projections are disjoint.
    return all(np.all((lowest > top+GAP) | (radii+GAP < distance)) for top, distance in nearby)


class PlacementScene:
    def __init__(self, bodies, pockets):
        self.bodies = bodies
        self.pockets = pockets

    def bounded_push(self, tool, target):
        return (tool in self.bodies and self.bodies[tool].kind == "Hammer"
                and target in self.bodies and self.bodies[target].kind == "Nail"
                and "slide" in self.bodies[target].asset)

    def witness(self, source, target, action, reserved):
        """Use initial obstacles plus slots reserved by this exact prefix."""
        if source not in self.bodies or target not in self.bodies or source == target or target in reserved:
            return None
        obj, receiver = self.bodies[source], self.bodies[target]
        kind = obj.kind, receiver.kind
        upright = receiver.axes[2, 2]
        if upright <= 0 or (upright < .995 and kind[1] != "Plate" and kind != ("Toy", "CommonContainer")):
            return None
        if action != ("insert" if kind[1] == "Vase" else "place"):
            return None
        obstacles = []
        for name, body in self.bodies.items():
            if name in (source, target) or name in reserved:
                continue
            if body.kind in ("Table", "Counter") and body.position[2] < receiver.position[2]:
                continue
            if "parts" in body.asset:
                for low, high in np.asarray(body.asset["parts"]):
                    box = ((low+high)/2 + CORNERS*(high-low)/2) @ body.axes.T + body.position
                    corners = (box-receiver.position) @ receiver.axes
                    obstacles.append((corners.min(axis=0), corners.max(axis=0)))
            else:
                corners = (body.corners-receiver.position) @ receiver.axes
                obstacles.append((corners.min(axis=0), corners.max(axis=0)))
        for name, (destination, point, half) in reserved.items():
            if name == source:
                continue
            if destination != target:
                return None
            obstacles.append((point-half, point+half))

        asset = receiver.asset
        size = np.ptp(obj.asset["bounds"], axis=0)
        origin = np.zeros(2)
        if kind == ("BilliardBall", "BilliardTable"):
            selector = self.pockets.get(target)
            pocket = asset["pockets"].get(selector) if isinstance(selector, str) else None
            if pocket is None:
                return None
            center = np.asarray(pocket[:2])
            half = size[:2]/2
            # The pocket floor provides support. Include every wall and rail
            # above it, including geometry outside the named pocket body.
            obstacles.extend((lo, hi) for lo, hi in map(np.asarray, asset["solids"])
                             if hi[2] > pocket[2]+.005+1e-6)
            if max(size) < .1-GAP and free(center, half, obstacles):
                return center, half
        elif kind == ("Toy", "CommonContainer") and "solids" in asset:
            # An open box permits protrusion above the rim. Keep the centre
            # below the rim and the full horizontal projection between walls.
            solids = np.asarray(asset["solids"])
            floor = solids[:, 1, 2].min()
            walls = [(low, high) for low, high in solids if high[2] > floor+GAP]
            if len(walls) != 4:
                return None
            orientations = [np.sort(size)]
            if "rotated" in obj.asset:
                orientations.append(np.asarray(obj.asset["rotated"]["size"]))
            for extent in orientations:
                if extent[2]/2+GAP >= min(high[2] for _, high in walls)-floor:
                    continue
                half = extent[:2]/2
                offset = np.abs(receiver.axes[2, :2])*extent[2]/(2*upright)
                if upright < .995 and np.any(offset+GAP >= half):
                    if np.any(offset+GAP >= half[::-1]):
                        continue
                    half = half[::-1]
                if free(origin, half, obstacles+walls):
                    return origin, half
                inner = [np.maximum(lo[:2], -hi[:2]) for lo, hi in walls]
                limits = np.min([np.where(v > 0, v, np.inf) for v in inner], axis=0)
                if np.all(np.isfinite(limits)):
                    slot = support_slot({"half": limits}, half, obstacles+walls, gravity_offset=offset)
                    if slot is not None:
                        return slot
        elif kind == ("CommonGraspedEntity", "Vase"):
            bottom = asset["bounds"][1][2]-.05
            openings = [(origin, asset["opening"])]
            if "throat" in asset:
                openings.append((np.asarray(asset["throat"]["center"]), asset["throat"]["radius"]))
            for center, opening in openings:
                for key in ("stem", "angled_stem"):
                    stem = obj.asset.get(key)
                    if not stem or stem[0]+GAP >= opening:
                        continue
                    if insertion_clear(obj.asset, stem, center, bottom, obstacles):
                        return center, np.full(2, stem[1])
                    parts = obj.asset.get(key+"_parts")
                    if parts and clear_flower(parts, center, bottom, obstacles):
                        return center, np.full(2, stem[1])
        elif kind in (("Fruit", "Plate"), ("Ingredient", "Plate"), ("Hammer", "Counter"),
                      ("Poker", "PlaceMat"), ("ChemistryTube", "Table")):
            # Keep tubes upright, cards and tools flat on their support.
            footprint = np.sort(size)[:2] if kind[0] in ("Fruit", "Ingredient") else size[:2]
            if kind[1] == "Plate" and upright < .995:
                # The gravity line from the center of the oriented envelope
                # must intersect the base. Try laying the longest axis flat.
                for axis in (2, 1, 0):
                    extents = np.sort(size)
                    offset = np.abs(receiver.axes[2, :2])*extents[axis]/(2*upright)
                    slot = support_slot(asset, np.delete(extents, axis)/2, obstacles, gravity_offset=offset)
                    if slot is not None:
                        return slot
                return None
            slot = support_slot(asset, footprint/2, obstacles)
            if slot is None and kind[0] == "Hammer":
                # The tool can also rest on its side with the handle horizontal.
                slot = support_slot(asset, np.sort(size)[[0, 2]]/2, obstacles)
            return slot
        return None

