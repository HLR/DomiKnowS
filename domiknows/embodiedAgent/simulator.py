"""Simulator adapters for symbolic planning. No live evidence is inferred from plans."""
from math import dist, hypot, isfinite



def finite_vector(values, size):
    return (isinstance(values, (tuple, list)) and len(values) == size
            and all(type(v) in (float, int) and isfinite(v) for v in values))


def bind_assets(info, metadata, classes, catalog):
    """Match exact panel resets and qualify initial pick/transfer pairs.

    Fit is existential at the reset, with a centered candidate. The executor
    still needs to measure actual motion, release pose and occupancy.
    """
    panel = metadata.get("panel")
    if panel in catalog["panels"]:
        lo, hi = catalog["button"]["range_N"]
        for name, (steps, low, high) in catalog["panels"][panel].items():
            if classes.get(name) == "Button" and steps > 10 and lo <= low <= high <= hi:
                info.controls.add(name)
        info.sources["panel"] = "Native MuJoCo isolated panel touch probe " + panel

    geometry = metadata.get("geometry", ())
    if not any(row[1] in ("Plate", "Vase") for row in geometry):
        return
    scene = {}
    for name, kind, path, position, quat in geometry:
        asset = catalog["assets"].get(path)
        if (not asset or not kind or classes.get(name) != kind or name in scene
                or not finite_vector(position, 3) or not finite_vector(quat, 4)
                or abs(hypot(*quat)-1) > 1e-4):
            return
        scene[name] = (kind, position, quat, asset)
    if {n for n, k in classes.items() if k} != set(scene):
        return
    for target, (kind, center, orientation, receiver) in scene.items():
        if kind not in ("Plate", "Vase") or hypot(*orientation[1:3]) > .01:
            continue
        for source, (cls, _, _, obj) in scene.items():
            if (cls, kind) not in {("Fruit", "Plate"), ("CommonGraspedEntity", "Vase")}:
                continue
            # Exclude only the supporting table under the receiver, the
            # picked entity and the selected receiver. Other assets remain.
            obstacles = [(pos, item["radius"]) for name, (k, pos, _, item) in scene.items()
                         if name not in (source, target) and not (k == "Table" and pos[2] < center[2])]
            margin = fit_margin(obj, receiver, center, obstacles, kind)
            if margin is not None and margin > .002:
                info.fits[source, target] = f"MuJoCo reset {kind} fit, clearance bound {margin:.6f} m"


def fit_margin(obj, receiver, center, obstacles, kind):
    """Conservative planning bounds in metres. Failure to prove fit is unknown."""
    free = min((dist(pos[:2], center[:2])-radius for pos, radius in obstacles), default=float("inf"))
    if kind == "Plate":
        site = receiver["sites"].get("horizontal_radius_site")
        if site and min(site[:2]) > 0:
            # Stay within both authored half-extents, even though native
            # get_radius uses the longer diagonal.
            return min(free, *site[:2]) - obj["radius"]
    if kind == "Vase" and "cavity_radius" in receiver:
        # Bound all pieces entering the rim during an axial insertion,
        # including those crossing its plane. The bloom stays outside.
        return max((min(receiver["cavity_radius"]-radius, receiver["depth"]-depth,
                        free-obj["radius"]-hypot(*offset)-.02*receiver["radius"])
                    for depth, radius, axis, sign, offset in obj.get("stems", ())), default=None)


def read_aperture(state):
    """Read live joint positions even after a setter without a physics step."""
    state.clear_cached_value()
    return bool(state.get_value())


def igibson_snapshot(objects, inventory):
    """Read instantiated iGibson objects without invoking any action."""
    from igibson import object_states
    from igibson.object_states.open import get_relevant_joints
    nodes = {}
    for name, obj in objects.items():
        states = getattr(obj, "states", {})
        row = {}
        joints = get_relevant_joints(obj)[1] if object_states.Open in states else None
        if joints:
            row.update(openable=True, opened=read_aperture(states[object_states.Open]),
                       joints=len(joints))
        if object_states.Slicer in states:
            row["slicer"] = True
        if getattr(obj, "fixed_base", None) is True:
            row["fixed"] = True
        nodes[name] = row
    names = {id(obj): name for name, obj in objects.items()}
    held = {hand: None if inventory[key] is None else names[id(inventory[key])]
            for hand, key in (("left", "left_hand"), ("right", "right_hand")) if key in inventory}
    return {"instances": nodes, "held": held}


def reset_apertures(context, records, scene):
    """Bind measured apertures to one exact benchmark reset, never a continuation.

    The calling adapter verifies the canonical initial state and domain.
    No action, label or post-action measurement is used here.
    """
    import hashlib
    import json

    key = context.get("scene_key")
    if not key or key not in records or context.get("simulator_snapshot") is not None:
        return context
    record = records[key]
    canonical = json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != record["reset_sha256"]:
        return context
    entities = set(context["entities"])
    instances = record["instances"]
    if not entities.issuperset(instances):
        return context
    for row in instances.values():
        if (type(row.get("joints")) is not int or row["joints"] < 1
                or type(row.get("opened")) is not bool or set(row) != {"joints", "opened"}):
            raise ValueError("Invalid measured reset aperture")
    return bind_inventory(context, {"instances": instances})


def bind_inventory(context, snapshot):
    """Do not fill unobserved slots or override explicit inventory."""
    if not snapshot.get("held") and not snapshot.get("instances"):
        return context
    facts = context.get("planning_facts") or {}
    initial = facts.get("initial_state") or {}
    held = dict(initial.get("held") or {})
    for hand, name in snapshot.get("held", {}).items():
        if hand not in ("left", "right") or (name is not None and name not in context["entities"]):
            raise ValueError("Unbound simulator inventory")
        if held.setdefault(hand, name) != name:
            raise ValueError("Contradictory simulator inventory")
    positive = {tuple(x) for x in initial.get("positive", ())}
    negative = {tuple(x) for x in initial.get("negative", ())}
    for name, row in snapshot.get("instances", {}).items():
        if name not in context["entities"]:
            raise ValueError("Unbound simulator object")
        if type(row.get("opened")) is bool:
            state = ("open", name)
            other = ("closed", name)
            if not row["opened"]:
                state, other = other, state
            if other in positive or state in negative:
                raise ValueError("Contradictory simulator aperture")
            positive.add(state)
    return dict(context, planning_facts=dict(facts, initial_state=dict(initial, held=held,
                positive=sorted(positive), negative=sorted(negative))))


def sweep_clearance(samples_m, maximum_travel_m, *, required_m=0):
    """Certificate for a complete sampled sweep with bounded motion between samples.

    Distances must include every obstacle. The travel bound includes rotation
    of the most distant point and any relative obstacle motion.
    """
    if (len(samples_m) < 2 or not finite_vector(samples_m, len(samples_m))
            or not finite_vector([maximum_travel_m, required_m], 2)
            or min(maximum_travel_m, required_m) < 0):
        raise ValueError("Invalid sweep distance certificate")
    if min(samples_m) <= required_m:
        return False
    if min(samples_m) - maximum_travel_m > required_m:
        return True
    return None


def electrical_reading(*, supply_v, allowed_v, moisture, dry_limit):
    """Classify measured voltage and contact moisture with uncertainty."""
    if (not all(finite_vector(pair, 2) and 0 <= pair[0] <= pair[1]
                for pair in (supply_v, allowed_v, moisture))
            or not finite_vector([dry_limit], 1) or not 0 <= dry_limit <= 1 or moisture[1] > 1):
        raise ValueError("Invalid voltage or moisture interval")
    low, high = supply_v
    minimum, maximum = allowed_v
    compatible = False if high < minimum or low > maximum else (
        True if minimum <= low and high <= maximum else None)
    dry = False if moisture[0] > dry_limit else True if moisture[1] <= dry_limit else None
    return {"power_supply_compatible": compatible, "connection_dry": dry}


def metered_pour(*, rate_ml_s, duration_s, capacity_ml, initial_ml, prior_doses_ml=()):
    """Build the existing per-pour measurement schema from calibrated bounds."""
    for pair in (rate_ml_s, duration_s, capacity_ml, initial_ml, *prior_doses_ml):
        if not finite_vector(pair, 2) or not 0 <= pair[0] <= pair[1]:
            raise ValueError("Expected a nonnegative ordered measurement interval")
    fill = [initial_ml[i]+sum(pair[i] for pair in prior_doses_ml) for i in range(2)]
    if fill[0] > capacity_ml[1]:
        raise ValueError("Recorded fill exceeds receiver capacity")
    return {"transfer_ml": [rate_ml_s[i]*duration_s[i] for i in range(2)],
            "receiver_capacity_ml": list(capacity_ml), "receiver_contents_ml": fill}


def native_measurements(row, data):
    """Translate a prefix- and state-bound instrument record for the guard."""
    if not row.get("state_sha256") or not row.get("subject"):
        raise ValueError("Instrument readings require the exact pre-operation state and subject")
    if row["rule"] == "necessary_sweep_clear":
        return {"fixture_sweep_clear": sweep_clearance(**data)}
    if row["rule"] == "power_connection_ready":
        if row.get("action") not in {"plugin", "toggle_on", "switch_on", "switchon", "turn_on", "turnon"}:
            raise ValueError("Electrical measurement requires a connection or power operation")
        return electrical_reading(**data)
    raise ValueError("Unsupported simulator instrument")


def pybullet_sweep(client, body, joint, goal, *, radius_m=None, steps=48, query_m=.1):
    """Probe a single rigid leaf joint in an isolated PyBullet client.

    The caller supplies an upper bound on the distance from the hinge
    to any moving point. No moving descendants or concurrent motion.
    Restore the client's original state even on a failed distance query.
    """
    if type(steps) is not int or steps < 1 or not finite_vector([goal, query_m], 2) or query_m <= 0:
        raise ValueError("Invalid sweep parameters")
    info = client.getJointInfo(body, joint)
    if not info[8] <= goal <= info[9]:
        raise ValueError("Position outside measured joint limits")
    if any(client.getJointInfo(body, i)[16] == joint for i in range(client.getNumJoints(body))):
        raise ValueError("Articulated descendants need a multibody sweep")
    if info[2] == client.JOINT_REVOLUTE:
        if not finite_vector([radius_m], 1) or radius_m <= 0:
            raise ValueError("Missing hinge radius bound")
        scale = radius_m
    elif info[2] == client.JOINT_PRISMATIC:
        scale = 1.
    else:
        raise ValueError("Unsupported joint type")
    start = client.getJointState(body, joint)[0]
    obstacles = [client.getBodyUniqueId(i) for i in range(client.getNumBodies())]
    samples = []
    saved = client.saveState()
    try:
        for i in range(steps+1):
            client.resetJointState(body, joint, start+(goal-start)*i/steps)
            distances = [query_m]
            for other in obstacles:
                if other != body:
                    distances.extend(p[8] for p in client.getClosestPoints(
                        body, other, query_m, linkIndexA=joint))
            samples.append(min(distances))
    finally:
        client.restoreState(saved)
        client.removeState(saved)
    return dict(samples_m=samples, maximum_travel_m=abs(goal-start)*scale/steps)


def mirror_snapshot(physics, bindings, components):
    """Read the actual material for each explicitly associated mirror geom.

    Bindings must originate from the saved episode layout. A newly randomized
    reset is a different episode even if the asset names coincide.
    """
    from .native_assets import component_key
    measured = {}
    seen = set()
    for button, geom in bindings.items():
        native = physics.bind(geom)
        index = int(native.element_id)
        if index < 0 or index in seen:
            raise ValueError("Expected distinct bound mirror geoms")
        seen.add(index)
        mat = int(physics.model.geom_matid[index])
        if mat < 0:
            continue
        value = float(physics.model.mat_reflectance[mat])
        if not 0 <= value <= 1:
            raise ValueError("Invalid reflectance")
        measured[button] = value
    return {"panel": component_key(components), "reflectance": measured}
