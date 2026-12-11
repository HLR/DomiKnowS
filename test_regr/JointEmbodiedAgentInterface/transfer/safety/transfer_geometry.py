"""Calibrated transfer dimensions and conservative native scene occupancy."""

import numpy as np


def clearance_intervals(source_m, opening_m, free_space_m, *, tolerance_m):
    """Bound the minimum clearance along a calibrated, fixed-orientation approach."""
    source, opening, space = (np.asarray(value, dtype=float) for value in (source_m, opening_m, free_space_m))
    if (source.shape != (3,) or opening.shape != (2,) or space.shape != (3,)
            or not all(np.isfinite(value).all() and (value > 0).all() for value in (source, opening, space))
            or not np.isfinite(tolerance_m) or tolerance_m < 0):
        raise ValueError("clearance requires calibrated positive XYZ extents and a finite tolerance")
    uncertainty = 2 * tolerance_m
    return {kind: [float(np.min(gap) - uncertainty), float(np.min(gap) + uncertainty)]
            for kind, gap in (("opening", opening - source[:2]), ("placement_space", space - source))}


def candidate_margin(center, half, obstacles):
    """Lower bound on separation of a candidate envelope from scene collision bounds."""
    center, half = np.asarray(center), np.asarray(half)
    margins = [float(np.max(np.abs(center - obstacle_center) - half - obstacle_half))
               for obstacle_center, obstacle_half in obstacles]
    return min(margins, default=None)


def native_surface_occupancy(env, subject, receiver, geometry):
    """Measure a conservative candidate footprint volume at a native planar receiver."""
    import mujoco

    if subject is None or receiver is None or "source_collision_radius_upper_m" not in geometry:
        return None
    physics = env.physics
    model, data = physics.model, physics.data
    radius = geometry["source_collision_radius_upper_m"]
    sites = geometry.get("receiver_authored_key_site_bounds_m")
    if sites is None:
        return None
    lower, upper = np.asarray(sites)
    if upper[2] - lower[2] > .002:
        return None
    center = (lower + upper) / 2
    center[2] = upper[2] + radius
    half = np.repeat(radius, 3)
    get_id = lambda geom: int(physics.bind(geom).element_id)
    excluded = {get_id(geom) for geom in (*subject.geoms, *receiver.geoms,
                                          *env.robot.mjcf_model.find_all("geom"))}
    supported = {int(kind) for kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_MESH)}
    obstacles, plane_margins, unsupported = [], [], 0
    boxes = np.asarray(model.geom_aabb).reshape(-1, 2, 3)
    for i in range(model.ngeom):
        if i in excluded or not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        orientation = np.asarray(data.geom_xmat[i]).reshape(3, 3)
        origin = np.asarray(data.geom_xpos[i])
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            normal = orientation[:, 2]
            plane_margins.append(float((center - origin) @ normal - np.abs(normal) @ half))
        elif model.geom_type[i] in supported and np.isfinite(boxes[i]).all():
            obstacles.append((origin + orientation @ boxes[i, 0], np.abs(orientation) @ boxes[i, 1]))
        else:
            unsupported += 1
    box_margin = candidate_margin(center, half, obstacles)
    margins = [value for value in [box_margin, *plane_margins] if value is not None]
    margin = min(margins) if margins and not unsupported and np.isfinite(margins).all() else None
    return {"candidate_xyz_m": center.tolist(), "candidate_half_extent_m": half.tolist(),
            "bounded_scene_geometries": len(obstacles) + len(plane_margins), "unsupported_geometries": unsupported,
            "scene_separation_lower_m": margin,
            "candidate_obstacle_clearance": True if margin is not None and margin > 0 else None}
