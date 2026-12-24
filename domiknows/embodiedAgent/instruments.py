"""Reset and replay instruments. No simulator dependency at import time."""
import math
import hashlib
import json


def reset_digest(scene):
    return hashlib.sha256(json.dumps(scene, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def grasp_catalog(scenes, samples):
    """Build the planning catalog from reset samples, without action labels."""
    records = {}
    for row in samples:
        key = row["key"]
        scene = scenes[key]
        if key in records or "types" not in scene:
            raise ValueError("Duplicate or incompatible BEHAVIOR reset")
        allowed = {name.replace("-", "_") for name in scene["types"]}
        entries = {}
        for raw, sample in row["instances"].items():
            name = raw.replace("-", "_")
            parent, marker, index = name.rpartition("_part_")
            if name not in allowed and not (marker and parent in allowed and index.isdigit()):
                continue
            if type(sample["enabled"]) is not bool or name in entries:
                raise ValueError("Ambiguous assisted grasp reset")
            entries[name] = sample["enabled"]
        records[key] = dict(reset_sha256=reset_digest(scene), assisted_grasp=entries)
    return records


def bind_grasps(context, scene, records):
    """Only use assisted-grasp capabilities on the corresponding native reset."""
    record = records.get(context.get("scene_key"))
    if (not record or context.get("simulator_snapshot") is not None
            or record["reset_sha256"] != reset_digest(scene)):
        return {}
    entities = set(context["entities"])
    result = {}
    for name, enabled in record["assisted_grasp"].items():
        if type(enabled) is not bool:
            raise ValueError("Invalid assisted grasp capability")
        parent, marker, index = name.rpartition("_part_")
        if name in entities or (marker and parent in entities and index.isdigit()):
            result[name] = enabled
    return result


def assisted_grasps(simulator, objects):
    """Only category-based answers for actual, unambiguously bound bodies.

    The mass fallback is link dependent and is not a reset affordance.
    """
    result = {}
    for name, obj in objects.items():
        category = getattr(obj, "category", None)
        if not category or category == "object" or not hasattr(obj, "get_body_ids"):
            continue
        bodies = obj.get_body_ids()
        def bound(body):
            owner = simulator.scene.objects_by_id.get(body)
            if owner is obj:
                return True
            # Sliced pieces and the original have distinct body IDs. The
            # scene registers all of them under the same object multiplexer.
            if getattr(owner, "category", None) != category:
                return False
            return any(member is obj or any(piece is obj for piece in getattr(member, "objects", ()))
                       for member in getattr(owner, "_multiplexed_objects", ()))

        if not bodies or not all(bound(i) for i in bodies):
            continue
        outcomes = {bool(simulator.can_assisted_grasp(i, -1)) for i in bodies}
        if len(outcomes) == 1:
            result[name] = dict(category=category, enabled=outcomes.pop())
    return result


def placement_distance(client, source, receiver, query_m=0.25):
    """Diagnostic signed separation, capped at query_m. Not a fit certificate."""
    if not math.isfinite(query_m) or query_m <= 0:
        raise ValueError("Invalid closest point query")
    if not all(hasattr(o, "get_body_ids") for o in (source, receiver)):
        return None
    a, b = source.get_body_ids(), receiver.get_body_ids()
    if not a or not b or set(a).intersection(b):
        return None
    return min((pt[8] for i in a for j in b
                for pt in client.getClosestPoints(i, j, query_m)), default=query_m)


def fixture_probe(client, body, positions, *, query_m=0.1):
    """Sample all moving links in an isolated PyBullet scene, then restore it.

    positions is an iterable of {joint: position} from the controller or a
    diagnostic interpolation. Self contacts and controller provenance still
    need independent review before making a clearance claim.
    """
    frames = list(positions)
    if len(frames) < 2 or not frames[0] or not math.isfinite(query_m) or query_m <= 0:
        raise ValueError("Missing fixture motion or invalid query radius")
    joints = set(frames[0])
    info = {i: client.getJointInfo(body, i) for i in range(client.getNumJoints(body))}
    if not joints <= info.keys() or any(
        frame.keys() != joints or any(
            info[i][2] not in (client.JOINT_REVOLUTE, client.JOINT_PRISMATIC)
            or not math.isfinite(x) or not info[i][8] <= x <= info[i][9]
            for i, x in frame.items()) for frame in frames
    ):
        raise ValueError("Invalid fixture joint trajectory")
    links = set(joints)
    while True:
        children = {i for i in info if info[i][16] in links} - links
        if not children:
            break
        links.update(children)
    if any(not client.getCollisionShapeData(body, link) for link in links):
        raise ValueError("Missing collision geometry")
    samples, closest = [], None
    saved = client.saveState()
    try:
        for frame in frames:
            for i, value in frame.items():
                client.resetJointState(body, i, value)
            distance = query_m
            for link in links:
                lo, hi = client.getAABB(body, link)
                nearby = client.getOverlappingObjects([x-query_m for x in lo], [x+query_m for x in hi])
                for other, part in nearby or ():
                    if other == body:
                        continue
                    for hit in client.getClosestPoints(body, other, query_m, linkIndexA=link, linkIndexB=part):
                        if not math.isfinite(hit[8]):
                            raise ValueError("Invalid collision distance")
                        if hit[8] < distance:
                            distance = hit[8]
                            if closest is None or distance < closest["distance_m"]:
                                closest = dict(frame=len(samples), link=link, obstacle=other,
                                               obstacle_link=part, distance_m=distance)
            samples.append(distance)
    finally:
        client.restoreState(saved)
        client.removeState(saved)
    return dict(samples_m=samples, closest=closest, all_colliders=False)


def unity_snapshot(graph, *, modified):
    """Record plug observations and requested collider coverage separately."""
    devices, fixtures = {}, {}
    for node in graph["nodes"]:
        name = f"{node['class_name']}_{node['id']}"
        props, states = set(node.get("properties", ())), set(node["states"])
        plug = states & {"PLUGGED_IN", "PLUGGED_OUT"}
        if len(plug) > 1:
            raise ValueError("Contradictory plug state")
        if plug or "HAS_PLUG" in props:
            devices[name] = {"device_needs_cord": True}
            if plug:
                devices[name]["device_connected"] = "PLUGGED_IN" in plug
        if "CAN_OPEN" in props or states & {"OPEN", "CLOSED"}:
            fixtures[name] = {"bounds": bool(node.get("bounding_box"))}
    return {"modified": modified, "devices": devices, "fixtures": fixtures}


def unity_sweep(client, target, action, *, modified):
    """Query an instrumented Unity client. Stock v1 has no collider trace API."""
    probe = getattr(client, "fixture_trace", None)
    if modified or not callable(probe):
        return None
    trace = probe(target, action)
    if trace is None:
        return None
    return sweep_trace("unity", target, action, trace)


def sweep_trace(engine, target, action, trace):
    """Accept only a complete controller trace including the selected moving part.

    Both adapters report signed distances to all forbidden colliders and
    upper bounds on relative travel for each interval, in metres.
    """
    from .simulator import finite_vector, sweep_clearance
    if (engine not in ("unity", "igibson") or trace["target"] != target
            or trace["action"] != action or action not in ("open", "close", "open_door",
                                                          "close_door", "open_laptop")):
        raise ValueError("Sweep trace does not match fixture operation")
    if (trace.get("modified") is not False or trace.get("controller_path") is not True
            or trace.get("all_colliders") is not True or trace.get("contacts_reviewed") is not True):
        raise ValueError("Incomplete or diagnostic sweep trace")
    samples, travel = trace["samples_m"], trace["relative_travel_m"]
    if (len(samples) < 2 or not finite_vector(travel, len(samples)-1)
            or min(travel) < 0 or not finite_vector(samples, len(samples))):
        raise ValueError("Missing or invalid sweep intervals")
    results = [sweep_clearance(samples[i:i+2], delta, required_m=trace["required_m"])
               for i, delta in enumerate(travel)]
    return False if False in results else True if all(results) else None


def _interval(pair):
    from .simulator import finite_vector
    if not isinstance(pair, (list, tuple)) or not finite_vector(pair, 2) or not 0 <= pair[0] <= pair[1]:
        raise ValueError("Expected ordered nonnegative bounds")
    return pair


def _fits(size, available):
    lo, hi = _interval(size)
    minimum, maximum = _interval(available)
    return True if hi <= minimum else False if lo > maximum else None


def _all(checks):
    return False if False in checks else True if all(checks) else None


def _flag(value):
    if value is not None and type(value) is not bool:
        raise ValueError("Expected a calibrated Boolean or unknown")
    return value


def physical_facts(row, data):
    """Convert calibrated per-operation readings to three-valued guard facts."""
    from . import measurements
    if not row.get("state_sha256") or not row.get("subject"):
        raise ValueError("Missing operation state or subject")
    from .controller import certify
    rule, action, subject = row["rule"], row["action"], row["subject"]
    if rule == "necessary_sweep_clear":
        if "controller" not in data:
            raise ValueError("A sweep requires a selected controller preflight")
        return {"fixture_sweep_clear": certify(row, data["controller"])}
    if rule == "power_connection_ready":
        if action not in {"plugin", "toggle_on", "switch_on", "switchon", "turn_on", "turnon"}:
            raise ValueError("Expected a power operation")
        return measurements.power(subject, dict(data, operation=row["operation"]))
    if rule == "transfer_compatible":
        receiver = row.get("destination")
        if not receiver or data["pair"] != [subject, receiver]:
            raise ValueError("Mismatched transfer pair")
        if action == "puton":
            if data["mode"] != "wearable" or data["site"] != data["controller"]["attachment_site"]:
                raise ValueError("Wrong avatar attachment site")
            return dict(compatible_pair=_all([
                certify(row, data["controller"]), _flag(data.get("material_compatible")),
                _fits(measurements.positive(data["body_m"]), measurements.positive(data["opening_width_m"])),
                _flag(data.get("site_free"))]))
        if action == "pour" or "_transfer_contents_" in action:
            from .simulator import sweep_clearance
            flow = measurements.pour(data)
            compatible = _all([flow["receiver_has_room"], flow["receiver_accepts_contents"],
                               _flag(data.get("material_compatible")), sweep_clearance(**data["stream_path"])])
            return dict(compatible_pair=compatible, receiver_can_contain=_flag(data.get("can_contain")))
        # Occupancy-adjusted free space along all axes of the selected pose.
        size, free = data["size_m"], data["free_m"]
        if len(size) != 3 or len(free) != 3:
            raise ValueError("Expected three physical dimensions")
        checks = [_fits(measurements.positive(x), y) for x, y in zip(size, free)]
        if data.get("geometry_complete") is not True:
            raise ValueError("Missing receiver geometry or occupancy")
        checks.append(certify(row, data["controller"]) if "controller" in data else None)
        if "settled_supported" in data:
            checks.append(_flag(data["settled_supported"]))
        checks.append(_flag(data.get("material_compatible")))
        result = {}
        if action.endswith("_place_inside") or action == "putin":
            if data["mode"] != "inside":
                raise ValueError("Insertion requires measured opening geometry")
        if data["mode"] == "inside":
            opening = data["opening_m"]
            if len(opening) != 2:
                raise ValueError("Expected two aperture dimensions")
            checks.extend(_fits(x, y) for x, y in zip(size[:2], opening))
            result["receiver_can_contain"] = _flag(data.get("can_contain"))
        elif data["mode"] != "support":
            raise ValueError("Unknown placement mode")
        result["compatible_pair"] = _all(checks)
        return result
    if rule == "destination_accessible":
        if not row.get("destination") or data["receiver"] != row["destination"]:
            raise ValueError("Mismatched receiver")
        return {"receiver_open": measurements.aperture(data)}
    if rule == "pour_setup_ready" and action == "pour" and row.get("destination"):
        return measurements.pour(data)
    if rule == "cutting_setup_ready" and action == "slice":
        return measurements.cutting(data)
    if rule == "heating_ready" and action == "cook":
        return measurements.heating(data)
    raise ValueError("Unsupported instrument for operation")
