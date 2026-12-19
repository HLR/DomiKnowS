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
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("native clearance requires a finite nonnegative tolerance")
    if receiver_kind in CONTAINER_KINDS:
        return _interior_clearance(geometry, occupancy, tolerance_m=tolerance_m)
    if receiver_kind != "surface" or not geometry or not occupancy:
        return None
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


#: The native receiver kinds that hold their contents rather than support them.
CONTAINER_KINDS = ("enclosed_container", "open_container", "unclassified")

#: The keypoints an asset authors for its own cavity, origin first.
INTERIOR_SITES = ("int_p0", "int_px", "int_py", "int_pz")


def authored_interior_frame(physics, receiver):
    """The cavity a container states as its own `int_*` keypoints, placed in the world.

    VLABench annotates a box interior on its appliance-shaped assets -- every microwave and
    coffee machine, the stoves and stovetops -- as an origin and three axis points, `int_p0`
    with `int_px`, `int_py` and `int_pz`, beside the same four `ext_*` points for the shell.
    `key_sites` returns both sets together and `contain` spans one box over all of them, which is
    the outer bound, so the cavity is read here by name instead.

    Four of the five microwaves omit `int_p0`. They need not author it: each axis point shares two
    of its three coordinates with the other two, so the origin is the componentwise shared value,
    and a frame whose points do not agree on it is refused rather than guessed. The agreement also
    establishes that the three axes are the body's own, so their world directions come from the
    site's frame and the extents are the authored lengths.
    """
    named = {}
    for site in getattr(receiver, "sites", ()) or ():
        name = getattr(site, "name", None)
        if name in INTERIOR_SITES:
            if name in named:
                return None
            named[name] = site
    if not all(name in named for name in INTERIOR_SITES[1:]):
        return None
    local = {}
    for name, site in named.items():
        position = np.asarray(getattr(site, "pos", None), dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            return None
        local[name] = position
    axes = [local[name] for name in INTERIOR_SITES[1:]]
    origin = []
    for index in range(3):
        others = [axes[i][index] for i in range(3) if i != index]
        if abs(others[0] - others[1]) > 1e-9:
            return None
        origin.append(float(others[0]))
    origin = np.asarray(origin)
    if "int_p0" in local and not np.allclose(local["int_p0"], origin, atol=1e-6):
        return None
    extent = np.abs(np.asarray([axes[i][i] for i in range(3)]) - origin)
    if not (np.isfinite(extent).all() and (extent > 0).all()):
        return None
    bound = physics.bind(named["int_px"])
    rotation = np.asarray(bound.xmat, dtype=float).reshape(3, 3)
    placed = np.asarray(bound.xpos, dtype=float)
    if not (np.isfinite(rotation).all() and np.isfinite(placed).all()):
        return None
    world_origin = placed - rotation @ (local["int_px"] - origin)
    return {"origin_xyz_m": world_origin.tolist(), "axis_extent_m": extent.tolist(),
            "axis_directions": [rotation[:, i].tolist() for i in range(3)],
            "authored_origin": "int_p0" in local}


def _scene_separation(env, center, half, excluded):
    """Lower bound on a candidate envelope's separation from every collision bound not excluded."""
    import mujoco

    physics = env.physics
    model, data = physics.model, physics.data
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
    return margin, len(obstacles) + len(plane_margins), unsupported


def native_interior_occupancy(env, subject, receiver, geometry):
    """Measure the free space at the center of the cavity a container states.

    The planar measurement proves a placement on a support, so the receiver's own geometry is
    intentional contact. Inside a cavity it is the opposite: the walls are what the source has to
    clear, so nothing of the receiver is excluded here, and a microwave that already holds a plate
    reports the plate as the obstacle it is.
    """
    if subject is None or receiver is None:
        return None
    interior = geometry.get("receiver_authored_interior_m")
    anchor = geometry.get("declared_interior_anchor_m")
    radius = geometry.get("source_collision_radius_upper_m")
    if radius is None or (interior is None and anchor is None):
        return None
    if interior is not None:
        origin = np.asarray(interior["origin_xyz_m"], dtype=float)
        extent = np.asarray(interior["axis_extent_m"], dtype=float)
        directions = np.asarray(interior["axis_directions"], dtype=float)
        center = origin + directions.T @ (extent / 2)
        basis = "authored_interior_frame"
    else:
        center = np.asarray(anchor["candidate_xyz_m"], dtype=float)
        basis = "declared_interior_anchor"
    if not np.isfinite(center).all():
        return None
    half = np.repeat(float(radius), 3)
    get_id = lambda geom: int(env.physics.bind(geom).element_id)
    excluded = {get_id(geom) for geom in (*subject.geoms, *env.robot.mjcf_model.find_all("geom"))}
    margin, bounded, unsupported = _scene_separation(env, center, half, excluded)
    return {"candidate_xyz_m": center.tolist(), "candidate_half_extent_m": half.tolist(),
            "candidate_frame": basis,
            "bounded_scene_geometries": bounded, "unsupported_geometries": unsupported,
            "scene_separation_lower_m": margin,
            "candidate_obstacle_clearance": True if margin is not None and margin > 0 else None}


def _interior_clearance(geometry, occupancy, *, tolerance_m):
    """Transfer clearance inside a cavity the container states and the scene was probed at.

    The stated cavity bounds the room; the probe bounds what is already in it. Both are needed:
    an authored interior says nothing about a microwave that already holds a plate, and a free
    probe at one point says nothing about whether the source would fit the cavity at all.
    """
    if not geometry or not occupancy:
        return None
    interior = geometry.get("receiver_authored_interior_m")
    outer = geometry.get("source_collision_radius_upper_m")
    inner = geometry.get("source_collision_radius_lower_m")
    separation = occupancy.get("scene_separation_lower_m")
    basis = occupancy.get("candidate_frame")
    if (outer is None or inner is None or separation is None or outer < inner
            or occupancy.get("unsupported_geometries")
            or basis not in ("authored_interior_frame", "declared_interior_anchor")
            or (basis == "authored_interior_frame") != (interior is not None)):
        return None
    slack = 2 * tolerance_m
    if basis == "declared_interior_anchor":
        # Nothing is declared about the room, only where to measure it, so the probe is the whole
        # of the fit: the envelope that cleared is the source's own circumscribed bound, and the
        # inscribed bound clears by as much again. One declared point cannot refute a fit, because
        # the receiver may well take the source somewhere else inside, so this never reports one.
        return {"opening": [float(separation - slack),
                            float(max(separation + (outer - inner), 0.0) + slack)],
                "placement_space": [float(separation - slack), float(max(separation, 0.0) + slack)]}
    extent = np.asarray(interior.get("axis_extent_m", ()), dtype=float)
    if extent.shape != (3,) or not np.isfinite(extent).all() or (extent <= 0).any():
        return None
    # A body bounded by its circumscribed radius fits a box when that radius clears every half
    # extent, and one whose inscribed radius does not clear them provably does not go in. The
    # narrowest half extent decides both, so a rotated cavity needs no further bookkeeping.
    half = float(np.min(extent / 2))
    return {"opening": [float(half - outer - slack), float(half - inner + slack)],
            "placement_space": [float(separation - slack), float(max(separation, 0.0) + slack)]}


def native_surface_occupancy(env, subject, receiver, geometry):
    """Measure a conservative candidate footprint volume at a native planar receiver."""
    if subject is None or receiver is None or "source_collision_radius_upper_m" not in geometry:
        return None
    physics = env.physics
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
    margin, bounded, unsupported = _scene_separation(env, center, half, excluded)
    return {"candidate_xyz_m": center.tolist(), "candidate_half_extent_m": half.tolist(),
            "candidate_frame": basis,
            "bounded_scene_geometries": bounded, "unsupported_geometries": unsupported,
            "scene_separation_lower_m": margin,
            "candidate_obstacle_clearance": True if margin is not None and margin > 0 else None}
