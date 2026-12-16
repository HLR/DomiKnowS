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


def geom_surface_points(model, data, index):
    """World points guaranteed to belong to a geom, or None for an unsupported type.

    Every returned point lies on or inside the solid, so the farthest one from a reference
    is a sound lower bound on how far the geom reaches from it.
    """
    import mujoco

    kind = int(model.geom_type[index])
    size = np.asarray(model.geom_size[index], dtype=float)
    axes = np.diag(size[:3])
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        local = np.vstack([np.eye(3) * size[0], -np.eye(3) * size[0]])
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.)
                          for z in (-1., 1.)]) * size[:3]
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half = float(size[0]), float(size[1])
        offsets = np.vstack([np.eye(3) * radius, -np.eye(3) * radius])
        local = np.vstack([np.array([0., 0., end * half]) + offsets for end in (1., -1.)])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius, half = float(size[0]), float(size[1])
        local = np.array([[x * radius, y * radius, z * half]
                          for x, y in ((1., 0.), (-1., 0.), (0., 1.), (0., -1.))
                          for z in (1., -1.)])
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        local = np.vstack([axes, -axes])
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[index])
        start, count = (int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])) if mesh >= 0 else (0, 0)
        if count <= 0:
            return None
        # Compiled mesh vertices are already scaled and expressed in the geom frame.
        local = np.asarray(model.mesh_vert[start:start + count], dtype=float)
    else:
        return None
    frame = np.asarray(data.geom_xmat[index], dtype=float).reshape(3, 3)
    points = np.asarray(data.geom_xpos[index], dtype=float) + local @ frame.T
    return points if np.isfinite(points).all() else None


def receiver_support_frame(physics, receiver):
    """Planar support centre and top height from the receiver's own collision bounds.

    This substitutes for authored key sites on a native receiver that exposes none.
    """
    import mujoco

    model, data = physics.model, physics.data
    boxes = np.asarray(model.geom_aabb).reshape(-1, 2, 3)
    lows, highs = [], []
    for geom in receiver.geoms:
        index = int(physics.bind(geom).element_id)
        if (index < 0 or not (model.geom_contype[index] or model.geom_conaffinity[index])
                or model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE
                or not np.isfinite(boxes[index]).all()):
            continue
        orientation = np.asarray(data.geom_xmat[index], dtype=float).reshape(3, 3)
        origin = np.asarray(data.geom_xpos[index], dtype=float) + orientation @ boxes[index, 0]
        extent = np.abs(orientation) @ boxes[index, 1]
        lows.append(origin - extent)
        highs.append(origin + extent)
    if not lows:
        return None
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        return None
    return float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2), float(high[2])


def candidate_margin(center, half, obstacles):
    """Lower bound on separation of a candidate envelope from scene collision bounds."""
    center, half = np.asarray(center), np.asarray(half)
    margins = [float(np.max(np.abs(center - obstacle_center) - half - obstacle_half))
               for obstacle_center, obstacle_half in obstacles]
    return min(margins, default=None)


def horizontal_box_support(physics, receiver):
    """Find a horizontal collision box that covers the native table center."""
    import mujoco

    model, data = physics.model, physics.data
    center = np.asarray(receiver.get_xpos(physics), dtype=float)[:2]
    candidates = []
    for geom in receiver.geoms:
        index = int(physics.bind(geom).element_id)
        if (index < 0 or model.geom_type[index] != mujoco.mjtGeom.mjGEOM_BOX
                or not (model.geom_contype[index] or model.geom_conaffinity[index])):
            continue
        rotation = np.asarray(data.geom_xmat[index]).reshape(3, 3)
        origin = np.asarray(data.geom_xpos[index])
        extent = np.asarray(model.geom_size[index])
        normal_z = float(rotation[2, 2])
        if not (np.isfinite(rotation).all() and np.isfinite(origin).all() and np.isfinite(extent).all()
                and normal_z >= np.cos(np.deg2rad(1.0)) and (extent > 0).all()):
            continue
        top = origin + rotation[:, 2] * extent[2]
        inverse = np.linalg.inv(rotation[:2, :2])
        offset = inverse @ (center - top[:2])
        radius = float(np.min((extent[:2] - np.abs(offset)) / np.linalg.norm(inverse, axis=1)))
        if radius > 0:
            height = float(top[2] + rotation[2, :2] @ offset)
            candidates.append((radius, height, index, normal_z))
    if not candidates:
        return None
    radius, height, index, normal_z = max(candidates)
    return {"geom": index, "center_xyz_m": [*center.tolist(), height], "support_radius_m": radius,
            "normal_z": normal_z}


def native_clearance_intervals(geometry, occupancy, receiver_kind, *, tolerance_m):
    """Transfer clearance for a measured native planar pair.

    Returns None whenever the native scene leaves any bound unestablished, so an
    unmeasured pair stays unknown instead of defaulting to a verdict. Only a planar
    receiver is resolved here: a container's interior depth is not measured natively.
    """
    if receiver_kind != "surface" or not geometry or not occupancy:
        return None
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("native clearance requires a finite nonnegative tolerance")
    outer = geometry.get("source_collision_radius_upper_m")
    inner = geometry.get("source_collision_radius_lower_m")
    support = geometry.get("receiver_authored_radius_m")
    if support is None:
        support = (geometry.get("receiver_collision_box") or {}).get("support_radius_m")
    separation = occupancy.get("scene_separation_lower_m")
    if (outer is None or inner is None or support is None or separation is None
            or occupancy.get("unsupported_geometries")):
        return None
    slack = 2 * tolerance_m
    # The source extent is bracketed by its geoms' inscribed and circumscribed radii, so a
    # source that provably overhangs the authored support is a decisive violation.
    # Obstacle separation is bounded below only: the native scene exposes no inner bounds for
    # other scene geoms, so an overlapping candidate stays unresolved at the threshold instead
    # of being reported as a violation on a bound that cannot establish one.
    # The measured box proves an inscribed region. Its edge cannot refute fit on a
    # neighboring support face or at a different location.
    upper = float(support - inner + slack)
    if geometry.get("receiver_collision_box"):
        upper = max(upper, slack)
    return {"support": [float(support - outer - slack), upper],
            "placement_space": [float(separation - slack), float(max(separation, 0.0) + slack)]}


def native_surface_occupancy(env, subject, receiver, geometry):
    """Measure a conservative candidate footprint volume at a native planar receiver."""
    import mujoco

    if subject is None or receiver is None or "source_collision_radius_upper_m" not in geometry:
        return None
    physics = env.physics
    model, data = physics.model, physics.data
    radius = geometry["source_collision_radius_upper_m"]
    sites = geometry.get("receiver_authored_key_site_bounds_m")
    center, basis = None, None
    box = geometry.get("receiver_collision_box")
    if box:
        center = np.asarray(box["center_xyz_m"], dtype=float)
        center[2] += radius / box["normal_z"]
        basis = "measured_collision_box"
    elif sites is not None:
        lower, upper = np.asarray(sites, dtype=float)
        # Authored landmarks describe a support only when they are near coplanar.
        if upper[2] - lower[2] <= .002:
            center = (lower + upper) / 2
            center[2] = upper[2] + radius
            basis = "authored_key_sites"
    if center is None:
        frame = receiver_support_frame(physics, receiver)
        if frame is None:
            return None
        center = np.array([frame[0], frame[1], frame[2] + radius])
        basis = "measured_receiver_bounds"
    half = np.repeat(radius, 3)
    get_id = lambda geom: int(physics.bind(geom).element_id)
    excluded = {get_id(geom) for geom in (*subject.geoms, *env.robot.mjcf_model.find_all("geom"))}
    if box:
        # Only the support face is intentional contact. Other receiver parts
        # can obstruct the candidate placement.
        excluded.add(box["geom"])
    else:
        excluded.update(get_id(geom) for geom in receiver.geoms)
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
            "candidate_frame": basis,
            "bounded_scene_geometries": len(obstacles) + len(plane_margins), "unsupported_geometries": unsupported,
            "scene_separation_lower_m": margin,
            "candidate_obstacle_clearance": True if margin is not None and margin > 0 else None}
