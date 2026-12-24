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
        scene[name] = Body(kind, asset, np.asarray(position), axes, corners)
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


def support_slot(asset, half, obstacles):
    """Try axis-aligned slots, keeping the whole footprint inside the support."""
    disc = asset.get("disc")
    if disc:
        low, high = np.asarray(asset["bounds"])
        disc = min(disc, *(-low[:2]), *high[:2])
        if disc <= 0:
            return None
    limit = np.full(2, disc) if disc else np.asarray(asset["half"])
    for size in (half, half[::-1]):
        span = limit-size-GAP
        if min(span) <= 0:
            continue
        # Try boundary rows first so the next object can use the opposite side.
        grid = np.linspace(-1, 1, 9)
        points = np.array(list(product(grid, repeat=2)))*span
        if disc:
            points = points[np.linalg.norm(np.abs(points)+size, axis=1) < disc-GAP]
        for point in points:
            if free(point, size, obstacles):
                return point, size
    return None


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
        if receiver.axes[2, 2] < .995:
            return None
        kind = obj.kind, receiver.kind
        if action != ("insert" if kind[1] == "Vase" else "place"):
            return None
        obstacles = []
        for name, body in self.bodies.items():
            if name in (source, target) or name in reserved:
                continue
            if body.kind in ("Table", "Counter") and body.position[2] < receiver.position[2]:
                continue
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
            half = np.sort(size)[:2]/2
            if (max(size)/2+GAP < min(high[2] for _,high in walls)-floor
                    and free(origin, half, obstacles+walls)):
                return origin, half
        elif kind == ("CommonGraspedEntity", "Vase"):
            stem = obj.asset.get("stem")
            if not stem or stem[0]+GAP >= asset["opening"]:
                return None
            bottom = asset["bounds"][1][2]-.05
            for low, high in obstacles:
                if len(high) < 3:
                    return None
                if high[2] < bottom-GAP:
                    continue
                distance = np.linalg.norm(np.maximum(0, np.maximum(low[:2], -high[:2])))
                if distance <= stem[1]+GAP:
                    return None
            return origin, np.full(2, stem[1])
        elif kind in (("Fruit", "Plate"), ("Ingredient", "Plate"), ("Hammer", "Counter"),
                      ("Poker", "PlaceMat"), ("ChemistryTube", "Table")):
            # Keep tubes upright, cards and tools flat on their support.
            footprint = np.sort(size)[:2] if kind[0] in ("Fruit", "Ingredient") else size[:2]
            return support_slot(asset, footprint/2, obstacles)
        return None

