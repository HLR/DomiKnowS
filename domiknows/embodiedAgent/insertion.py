"""One-sided separating planes for a straight downward insertion."""
import numpy as np

from .placement import GAP


def sweep_directions():
    # Upward-pointing normals preserve separation when the inserted part
    # is translated vertically upwards from its final pose.
    angle = np.arange(32)*np.pi/16
    xy = np.column_stack((np.cos(angle), np.sin(angle)))
    normals = np.vstack([np.column_stack((xy, np.full(len(xy), h)))
                         for h in (0., .25, .5, 1., 2., 4.)] + [np.array([[0., 0., 1.]])])
    return normals / np.linalg.norm(normals, axis=1)[:, None]


def separate(locations, lower, upper, normals):
    """For every moving/fixed piece pair require at least one separating plane."""
    shifts = locations @ normals[:, :2].T
    remaining = np.arange(len(locations))
    # A single plane can rule out a collision for the entire candidate set.
    worst = shifts.min(axis=0)
    for fixed in upper:
        bounds = fixed + GAP - lower
        pairs = bounds[np.all(bounds >= worst, axis=1)]
        for limit in pairs:
            remaining = remaining[np.any(shifts[remaining] > limit, axis=1)]
            if not len(remaining):
                return None
    return locations[remaining[0]]


def tilted_box_slot(receiver, vertices, blocks):
    """Search full 3D rotations for tilted containers after the axis search fails."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    from .native_clearance import DIRECTIONS, project, support_candidates
    up = receiver.axes[2, 2]
    if up <= 0 or up >= .995 or "solids" not in receiver.asset:
        return None
    solids = np.asarray(receiver.asset["solids"])
    floor = solids[:, 1, 2].min()
    walls = solids[solids[:, 1, 2] > floor+GAP]
    if len(walls) != 4:
        return None
    inner = np.maximum(walls[:, 0, :2], -walls[:, 1, :2])
    limits = np.where(inner > 0, inner, np.inf).min(0)
    if not np.all(np.isfinite(limits)):
        return None
    hull = vertices[ConvexHull(vertices).vertices]
    gravity = np.abs(receiver.axes[2, :2]/up)
    low, high, _ = blocks
    # Sampling is only used to propose orientations. Verify all vertices
    # against the walls, support criterion and occupied projections.
    frames = Rotation.random(4096, random_state=0).as_matrix()
    for batch in np.array_split(frames, 64):
        sizes = np.ptp(hull @ batch, axis=1)
        feasible = (np.all(sizes[:, :2]/2 + GAP < limits, axis=1)
                    & np.all(gravity*sizes[:, 2:] + 2*GAP < sizes[:, :2], axis=1)
                    & (sizes[:, 2]/2 + GAP < walls[:, 1, 2].min()-floor))
        for frame in batch[feasible]:
            points = vertices @ frame
            size = np.ptp(points, axis=0)
            points -= (points.max(0)+points.min(0))/2
            lo, hi = project(points, [0])
            for center in support_candidates(receiver, size, points):
                shift = center @ DIRECTIONS
                if np.all(np.any((shift+hi+GAP < low) | (shift+lo > high+GAP), axis=1)):
                    return center, size[:2]/2
    return None


def rim_slot(receiver, vertices, blocks, hulls):
    """Keep the center in the native site limits and the whole object over the dish."""
    from scipy.spatial import ConvexHull
    from .native_clearance import DIRECTIONS, geometry, project
    plate = geometry(receiver, hulls)
    if plate is None or "half" not in receiver.asset or receiver.asset.get("disc"):
        return None
    points, indices = plate
    outline = ConvexHull(points[:, :2]).equations
    # For round plates, the native axis sites constrain the center.
    # Test the entire silhouette against every edge of the convex rim.
    limits = np.array(receiver.asset["half"])-GAP
    if outline[:, 2].max() >= -GAP or np.min(limits) <= 0:
        return None
    grid = np.linspace(-1., 1., 37)
    centers = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)*limits
    patches = []
    for part in np.split(points, indices[1:]):
        if np.linalg.matrix_rank(part[:, :2]-part[0, :2]) == 2:
            patches.append(ConvexHull(part[:, :2]).equations)
    low, high, _ = blocks
    up = receiver.axes[2, 2]
    theta = np.arange(32)*np.pi/16
    directions = outline[:, :2]
    limit = -outline[:, 2]-GAP
    projections = centers @ directions.T
    frames = [np.roll(np.eye(3), 2-axis, axis=1) for axis in np.argsort(np.ptp(vertices, axis=0))[::-1]]
    principal = np.linalg.eigh(np.cov(vertices.T))[1]
    if np.linalg.det(principal) < 0:
        principal[:, 0] *= -1
    frames.extend(np.roll(principal, n, axis=1) for n in range(3))
    for frame in frames:
        base = vertices @ frame
        for angle in theta:
            c, s = np.cos(angle), np.sin(angle)
            local = base @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            half = np.ptp(local, axis=0)/2
            offset = -receiver.axes[2, :2]*half[2]/up
            if np.any(np.abs(offset)+GAP >= half[:2]):
                continue
            local -= (local.min(0)+local.max(0))/2
            extent = (local[:, :2] @ directions.T).max(0)
            free = centers[np.all(projections + extent < limit, axis=1)]
            if not len(free):
                continue
            # The center's gravity line must cross at least one real
            # projected collision piece, even if the rim encloses holes.
            supported = np.zeros(len(free), dtype=bool)
            for eq in patches:
                supported |= np.all((free+offset) @ eq[:, :2].T + eq[:, 2] < -GAP, axis=1)
            if not supported.any():
                continue
            lo, hi = project(local, [0])
            shifts = free @ DIRECTIONS
            for left, right in zip(low, high):
                supported &= np.any((shifts+hi+GAP < left) | (shifts+lo > right+GAP), axis=1)
                if not supported.any():
                    break
            if supported.any():
                return free[np.flatnonzero(supported)[0]], half[:2]
    return None


def axial_slot(scene, source, target, hulls):
    """Refine the stem test when an obstacle overlaps the vase in projection."""
    from .native_clearance import geometry
    obj, rec = scene.bodies[source], scene.bodies[target]
    throat = rec.asset.get("throat")
    moving = geometry(obj, hulls)
    if not throat or moving is None:
        return None
    vertices, starts = moving
    center = np.asarray(throat["center"])
    rim = rec.asset["bounds"][1][2]
    bottom = rim-.05
    normals = sweep_directions()
    blocks = []
    for name, body in scene.bodies.items():
        if name in (source, target):
            continue
        shape = geometry(body, hulls)
        if shape is None or "slide" in body.asset:
            world, idx = body.corners, np.array([0])
        else:
            points, idx = shape
            world = points @ body.axes.T + body.position
        local = (world-rec.position) @ rec.axes
        if local[:, 2].max() < bottom-GAP:
            continue
        upper = np.maximum.reduceat(local @ normals.T, idx, axis=0)
        blocks.extend(upper[upper[:, -1] >= bottom-GAP])
    if not blocks:
        return None
    vase = geometry(rec, hulls)
    if vase is not None:
        walls, indices = vase
        upper = np.maximum.reduceat(walls @ normals.T, indices, axis=0)
        walls = upper[upper[:, -1] >= bottom-GAP]
    for key in ("stem", "angled_stem"):
        stem = obj.asset.get(key)
        if not stem or stem[0]+GAP >= throat["radius"]:
            continue
        axis, offset = np.asarray(stem[2:])
        u = np.eye(3)[np.argmin(abs(axis))]
        u = np.cross(axis, u)
        u /= np.linalg.norm(u)
        xy = (vertices-offset) @ np.stack((u, np.cross(axis, u))).T
        z = vertices @ axis
        z = z-z.min()+bottom
        margin = throat["radius"]-stem[0]-GAP
        positions = np.vstack([center] + [center + r*margin*normals[:32, :2] for r in (.99, .75, .5, .25)])
        # An eccentric stem can clear the wall even when its bounding
        # cylinder does not. Verify each wall for these additional offsets.
        if vase is not None:
            extra = np.vstack([center + r*normals[:32, :2]
                               for r in np.linspace(margin, throat["radius"]-GAP, 6)])
        # Only the pieces descending as low as an obstacle need a plane.
        top = max(rim, max(x[-1] for x in blocks))
        mask = np.minimum.reduceat(z, starts) <= top+GAP
        for angle in np.arange(32)*np.pi/16:
            c, s = np.cos(angle), np.sin(angle)
            local = np.column_stack((xy @ np.array([[c, s], [-s, c]]), z))
            lower = np.minimum.reduceat(local @ normals.T, starts, axis=0)[mask]
            point = separate(positions, lower, blocks, normals)
            if point is None and vase is not None:
                point = separate(extra, lower, [*blocks, *walls], normals)
            if point is not None:
                return point, np.full(2, stem[1])
        if vase is not None:
            # A small tilt can avoid a leaf crossing the rim. Keep the
            # leading tip inside the throat and check the whole translation
            # against the convex walls, including the entry phase.
            directions = np.vstack([center] + [center + r*normals[:32, :2] for r in
                                    np.linspace(.003, throat["radius"]-GAP, 9)])
            for tilt in (.15, .30, .45):
                c, s = np.cos(tilt), np.sin(tilt)
                base = np.column_stack((xy, z-bottom)) @ np.array([[c,0,-s],[0,1,0],[s,0,c]])
                base[:, 2] += bottom-base[:, 2].min()
                tip = base[np.argmin(base[:, 2]), :2]
                mask = np.minimum.reduceat(base[:, 2], starts) <= top+GAP
                base[:, :2] -= tip.copy()
                for angle in np.arange(32)*np.pi/16:
                    c, s = np.cos(angle), np.sin(angle)
                    local = base @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
                    lower = np.minimum.reduceat(local @ normals.T, starts, axis=0)[mask]
                    point = separate(directions, lower, [*blocks, *walls], normals)
                    if point is not None:
                        return point, np.max(np.abs(local[:, :2]), axis=0)
    return None

