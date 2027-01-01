"""Physics tick instrumentation for embodied controllers (metres, seconds).

The Bullet probes run on a disposable replay, never on a live robot.
A sampled collision is useful even when continuous clearance is unknown.
"""
import math
from contextlib import contextmanager


def pose_retries(current, target, *, independent=True):
    """Backtrack a bounded learned pose, then isolate incompatible motion axes.

    The gripper command is preserved. Translation-only or rotation-only retries
    still need the caller's normal IK, joint-limit and collision checks.
    """
    import numpy as np

    start, end = (np.asarray(x, dtype=float) for x in (current, target))
    if start.size < 6 or end.shape != (7,) or not np.isfinite(end).all() or not np.isfinite(start[:6]).all():
        raise ValueError("Invalid end-effector pose")
    delta = end[:6] - start[:6]
    delta[3:] = np.arctan2(np.sin(delta[3:]), np.cos(delta[3:]))
    scales = [(1., 1.), (.5, .5), (.25, .25), (.125, .125)]
    if independent and np.linalg.norm(delta[:3]) > 1e-5 and np.linalg.norm(delta[3:]) > 1e-4:
        scales.extend(((1., 0.), (.5, 0.), (.25, 0.), (0., .5), (0., .25)))
    for translation, rotation in scales:
        pose = end.copy()
        pose[:3] = start[:3] + translation * delta[:3]
        pose[3:6] = start[3:6] + rotation * delta[3:]
        yield min(translation, rotation) if translation and rotation else max(translation, rotation), pose


def alternate_approaches(current, target, rejected_chunks):
    """Produce small robot-frame moves for the usual IK and control checks."""
    import numpy as np
    start = np.asarray(current[:6], dtype=float)
    if not np.isfinite(start).all() or not np.isfinite(target).all():
        return
    delta = target[:2] - start[:2]
    lateral = np.array([-delta[1], delta[0]])
    norm = np.linalg.norm(lateral)
    lateral = lateral / norm if norm > 1e-6 else np.array([1., 0.])
    sign = 1 if rejected_chunks % 2 else -1
    for offset, up, wrist in ((0., .006, 0.), (.004, .003, .025), (-.004, .003, -.025)):
        pose = np.r_[start, target[6]]
        pose[:2] += sign * offset * lateral
        pose[2] += up
        pose[5] += sign * wrist
        yield .375, pose


@contextmanager
def sandbox(client):
    state = client.saveState()
    try:
        yield
    finally:
        try:
            client.restoreState(state)
        finally:
            client.removeState(state)


def _distance(client, body, links, receiver=None, adjacent=(), margin=.05, contacts_only=False, support_hits=None):
    """Minimum forbidden separation and contacts on upward support faces."""
    closest, minimum, supported = None, margin, False
    for link in links:
        if not client.getCollisionShapeData(body, link):
            raise ValueError("Missing moving collision geometry")
        lo, hi = client.getAABB(body, link)
        if not all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lo, hi)):
            raise ValueError("Invalid moving bounds")
        nearby = client.getOverlappingObjects([x-margin for x in lo], [x+margin for x in hi])
        if not nearby or (body, link) not in nearby:
            raise ValueError("Incomplete collision broadphase")
        for other, part in nearby:
            if other == body and (part in links or (link, part) in adjacent):
                continue
            # Bullet can crash on closest-point queries between compound
            # produce meshes. Contact manifolds remain useful for diagnostics.
            hits = (client.getContactPoints(body, other, linkIndexA=link, linkIndexB=part)
                    if contacts_only else
                    client.getClosestPoints(body, other, margin, linkIndexA=link, linkIndexB=part))
            for hit in hits:
                gap = hit[8]
                if not math.isfinite(gap):
                    raise ValueError("Invalid collision distance")
                if other == receiver and hit[7][2] >= .95 and gap >= -.001:
                    if support_hits is not None and gap <= .0005:
                        support_hits.append((gap, hit[7][2]))
                    supported |= gap <= .0005
                    continue
                if gap < minimum:
                    minimum, closest = gap, [link, other, part]
    return minimum, closest, supported


def drive_fixture(client, body, goals, *, timeout_s=5., speed=.7, force=30., observe=None):
    """Track actual motor motion, including descendants and non-parent self collisions.

    Caller owns the replay. Bullet snapshots do not restore motor commands.
    Only use on passive joints. An alternate motor path is diagnostic.
    """
    info = {i: client.getJointInfo(body, i) for i in range(client.getNumJoints(body))}
    links = set(goals)
    if not links:
        return dict(status="stationary")
    for i, goal in goals.items():
        joint = info[i]
        if joint[2] not in (client.JOINT_PRISMATIC, client.JOINT_REVOLUTE) or not joint[8] <= goal <= joint[9]:
            return dict(status="invalid_goal")
    while True:
        extra = {i for i in info if info[i][16] in links} - links
        if not extra:
            break
        links.update(extra)
    # Shadow diagnostics exclude direct hinge mounts. Certification must
    # include the parent too, since it can be a large cabinet or housing.
    adjacent = {(i, info[i][16]) for i in goals} if observe is None else set()
    dt = client.getPhysicsEngineParameters()["fixedTimeStep"]
    samples = []
    with sandbox(client):
        try:
            for i, goal in goals.items():
                client.setJointMotorControl2(body, i, client.POSITION_CONTROL, targetPosition=goal,
                                             maxVelocity=speed, force=force)
            status = "timeout"
            for tick in range(int(timeout_s / dt)+1):
                if tick:
                    client.stepSimulation()
                else:
                    client.performCollisionDetection()
                gap, pair, _ = _distance(client, body, links, adjacent=adjacent)
                samples.append(gap)
                if observe is not None:
                    observe(tick, dt, gap)
                if gap <= 0:
                    status = "contact"
                    break
                if all(abs(client.getJointState(body, i)[0]-goal) <= .002 for i, goal in goals.items()):
                    status = "reached" if tick else "stationary"
                    break
            return dict(status=status, ticks=tick, dt=dt, minimum_m=min(samples), obstacle=pair,
                        moving_body=body,
                        samples_m=samples, modified=False, controller_path=False)
        finally:
            for i in goals:
                client.setJointMotorControl2(body, i, client.VELOCITY_CONTROL, force=0)


def settle_placement(client, source, destination, *, duration_s=.5, contacts_only=False, relation=None):
    """Observe release through settling. Collision checks include the receiver.

    Does not infer material compatibility, ingress or containment from support.
    """
    if source is None or destination is None:
        return dict(status="missing_pair")
    bodies, targets = source.get_body_ids(), destination.get_body_ids()
    if len(bodies) != 1 or len(targets) != 1 or bodies[0] == targets[0]:
        return dict(status="unsupported_pair")
    body, receiver = bodies[0], targets[0]
    links = range(-1, client.getNumJoints(body))
    dt = client.getPhysicsEngineParameters()["fixedTimeStep"]
    stable, minimum = 0, math.inf
    with sandbox(client):
        client.performCollisionDetection()
        for tick in range(math.ceil(duration_s/dt)+1):
            if tick:
                client.stepSimulation()
            gap, pair, supported = _distance(client, body, links, receiver, contacts_only=contacts_only)
            minimum = min(gap, minimum)
            if gap <= 0:
                return dict(status="contact", ticks=tick, minimum_m=minimum, obstacle=pair,
                            moving_body=body, receiver=receiver)
            linear, angular = client.getBaseVelocity(body)
            stable = stable+1 if supported and math.hypot(*linear)<.01 and math.hypot(*angular)<.05 else 0
        if contacts_only:
            return dict(status="manifold_only", ticks=tick)
        settled = (stable-1)*dt >= .1
        if settled and relation is not None and not relation():
            return dict(status="wrong_relation", ticks=tick)
        return dict(status="supported" if settled else "unsettled" if supported else "unsupported",
                    ticks=tick, dt=dt, minimum_m=minimum, stable_ticks=stable)



def certify(row, trace):
    """Check a selected controller preflight from the exact unmodified simulator state.

    Each tick supplies the minimum signed gap to *forbidden* geometry, and
    an upper bound on relative point travel since the previous tick, including
    rotational travel and dynamic obstacles. No endpoint interpolation.
    """
    from .simulator import finite_vector, sweep_clearance
    if type(trace.get("operation")) is not int or trace["operation"] < 0:
        raise ValueError("Invalid controller operation")
    for key in ("operation", "prefix_sha256", "state_sha256", "action", "subject", "destination"):
        if key not in trace or trace[key] != row.get(key):
            raise ValueError("Stale or mismatched controller " + key)
    if (trace.get("engine") not in {"igibson", "unity"} or trace.get("modified") is not False
            or trace.get("phase") != "preflight" or not isinstance(trace.get("controller"), str) or not trace["controller"].strip()
            or any(trace.get(k) is not True for k in ("selected", "all_colliders", "contacts_reviewed"))):
        raise ValueError("Expected complete selected controller preflight")
    frames = trace["frames"]
    if (len(frames) < 2 or type(trace["ticks"]) is not int or len(frames) != trace["ticks"]+1
            or any(type(f["tick"]) is not int or f["tick"] != i for i, f in enumerate(frames))):
        raise ValueError("Missing or reordered physics ticks")
    dt = trace["dt"]
    if not finite_vector([dt], 1) or dt <= 0:
        raise ValueError("Invalid physics step")
    gaps = [f["gap_m"] for f in frames]
    bounds = [f["travel_m"] for f in frames[1:]]
    checks = [sweep_clearance(gaps[i:i+2], delta, required_m=trace["required_m"])
              for i, delta in enumerate(bounds)]
    if row["rule"] == "necessary_sweep_clear":
        if (row["action"] not in {"open", "close", "open_door", "close_door", "open_laptop"}
                or not trace.get("part") or not finite_vector([f["position"] for f in frames], len(frames))):
            raise ValueError("Expected selected fixture and measured joint positions")
        from .physical_recovery import fixture_contacts
        checks.append(fixture_contacts(trace))
        if frames[0]["position"] == frames[-1]["position"]:
            checks.append(None)
    elif row["rule"] == "transfer_compatible" and row["action"] == "puton":
        if (row["destination"] != "character" or trace["engine"] != "unity"
                or not trace.get("attachment_site") or frames[0]["worn"] is not False):
            raise ValueError("Unbound wearable motion")
        for frame in frames:
            if frame["contacts"]:
                checks.append(False)
        if (frames[-1]["worn"] is not True or frames[-1]["held"] is not False
                or frames[0]["held"] is not True or trace.get("attachment_verified") is not True):
            checks.append(None)
    elif row["rule"] == "transfer_compatible":
        if not row.get("destination") or row["subject"] == row["destination"]:
            raise ValueError("Expected distinct placement objects")
        release = trace["release_tick"]
        if (type(release) is not int or not 0 < release < len(frames)-1
                or any(f["held"] is not (i < release) for i, f in enumerate(frames))):
            raise ValueError("Missing grasp, approach or release")
        if any(f["contacts"] for f in frames[:release]):
            checks.append(False)
        support = row["destination"]
        if row["action"].endswith(("_place_nextto", "_place_under", "_place_nextto_ontop")):
            support = trace.get("support_object")
            if not support or support == row["subject"] or trace.get("support_verified") is not True:
                raise ValueError("Relative placement requires an independent support")
        stable = 0
        for f in frames[release:]:
            linear, angular = f["speed_m_s"], f["speed_rad_s"]
            if not finite_vector([linear, angular], 2) or min(linear, angular) < 0:
                raise ValueError("Invalid settling velocities")
            supported = False
            for contact in f["contacts"]:
                gap, up = contact["gap_m"], contact["normal_z"]
                if not finite_vector([gap, up], 2) or abs(up) > 1:
                    raise ValueError("Invalid contact measurement")
                if contact["object"] != support or up < .95 or gap < -.001:
                    checks.append(False)
                elif gap <= .0005:
                    supported = True
            stable = stable+1 if supported and linear < .01 and angular < .05 else 0
        if (stable-1)*dt < .1 or trace.get("relation_verified") is not True:
            checks.append(None)
    else:
        raise ValueError("Unsupported controller operation")
    if False in checks:
        return False
    return True if all(checks) and trace.get("completed") is True else None


class ControllerProvider:
    """Request a synchronized preflight only for the current candidate operation."""

    def __init__(self, engine, scene, preflight):
        if not callable(preflight):
            raise ValueError("Expected a callable controller preflight")
        self.engine, self.scene, self.preflight = engine, scene, preflight

    def read(self, rule, index, prefix, action, subject, destination, state_hash):
        from .instruments import physical_facts
        if rule not in {"necessary_sweep_clear", "transfer_compatible", "power_connection_ready",
                        "destination_accessible", "pour_setup_ready", "cutting_setup_ready",
                        "heating_ready"} or not subject:
            return None
        row = dict(rule=rule, operation=index, prefix_sha256=prefix, action=action,
                   subject=subject, destination=destination, state_sha256=state_hash)
        request = dict(row, engine=self.engine, scene_sha256=self.scene)
        data = self.preflight(dict(request))
        if data is None:
            return None
        trace = data.get("controller")
        if trace is not None and (rule not in ("necessary_sweep_clear", "transfer_compatible")
                                  or action == "pour" or "_transfer_contents_" in action):
            raise ValueError("Motion trace cannot substitute for sensor binding")
        if trace is None:
            if data.get("binding") != request or data.get("modified") is not False:
                raise ValueError("Unbound physical measurement")
            source = "State-bound physical sensor"
        else:
            if trace["engine"] != self.engine or trace["scene_sha256"] != self.scene:
                raise ValueError("Unbound controller preflight")
            source = "Controller preflight " + trace["controller"]
        facts = physical_facts(row, data)
        return dict(row, facts={k: v for k, v in facts.items() if v is not None}, source=source)


def motor_preflight(request, client, body, joint, goal, *, relative_speed_bound, required_m, speed=.7, force=30.):
    """Run the selected single-axis Bullet controller in a disposable exact clone.

    The caller must bind the body and goal to the requested operation and
    supply an independently calibrated upper bound on relative point speed
    (including obstacles and rotation). Endpoint velocities do not suffice.
    """
    from .simulator import finite_vector
    if (request["engine"] != "igibson" or request["rule"] != "necessary_sweep_clear"
            or not finite_vector([relative_speed_bound, required_m], 2)
            or relative_speed_bound <= 0 or not 0 <= required_m < .05):
        raise ValueError("Invalid fixture preflight")
    if not finite_vector([speed, force], 2) or min(speed, force) <= 0:
        raise ValueError("Invalid motor command")
    # Include every moving descendant. Articulated child joints need a separate bound.
    links = {joint}
    while True:
        children = {i for i in range(client.getNumJoints(body))
                    if client.getJointInfo(body, i)[16] in links} - links
        if not children:
            break
        if any(client.getJointInfo(body, i)[2] != client.JOINT_FIXED for i in children):
            raise ValueError("Independent moving joint requires a multiaxis preflight")
        links.update(children)
    frames = []

    def observe(tick, dt, gap):
        position, velocity = client.getJointState(body, joint)[:2]
        if client.getJointInfo(body, joint)[2] == client.JOINT_PRISMATIC:
            if (abs(velocity) > relative_speed_bound or
                    (frames and abs(position-frames[-1]["position"]) > relative_speed_bound*dt)):
                raise ValueError("Observed motion exceeds calibrated bound")
        frames.append(dict(tick=tick, position=position, gap_m=gap, travel_m=relative_speed_bound*dt))

    result = drive_fixture(client, body, {joint: goal}, observe=observe, speed=speed, force=force)
    if len(frames) < 2:
        return None
    return dict(controller=dict(request, controller="bullet_position", phase="preflight",
                                modified=False, selected=True, all_colliders=True, contacts_reviewed=True,
                                part=str(joint), frames=frames, ticks=result["ticks"], dt=result["dt"],
                                required_m=required_m, completed=result["status"] == "reached"))


def placement_preflight(request, client, body, receiver, *, command, held, relation,
                        ticks, relative_speed_bound, required_m, geometry, support=None):
    """Run a selected rigid-object placement on a disposable synchronized clone.

    command(i) applies controls for the next physics step without stepping
    or teleporting. held() and relation() query the simulated grasp and the
    requested final spatial relation. The motion bound is independently
    calibrated for the whole scene, including the moving receiver.
    """
    from .simulator import finite_vector
    if (request["engine"] != "igibson" or request["rule"] != "transfer_compatible"
            or body == receiver or client.getNumJoints(body) or not request["destination"]
            or not finite_vector([relative_speed_bound, required_m], 2)
            or relative_speed_bound <= 0 or not 0 <= required_m < .05 or ticks < 2):
        raise ValueError("Invalid placement preflight")
    dt = client.getPhysicsEngineParameters()["fixedTimeStep"]
    support_name, support_body = request["destination"], receiver
    relative = request["action"].endswith(("_place_nextto", "_place_under", "_place_nextto_ontop"))
    if relative:
        if support is None or support[1] == body or not support[0]:
            raise ValueError("Missing support identity")
        support_name, support_body = support
    elif support is not None:
        raise ValueError("Direct placement must use the destination")
    frames, release = [], None
    with sandbox(client):
        client.performCollisionDetection()
        for i in range(ticks+1):
            if i:
                command(i)
                client.stepSimulation()
            grasp = held()
            if grasp is False and release is None:
                release = i
            hits = []
            gap, _, _ = _distance(client, body, [-1], None if grasp else support_body, support_hits=hits)
            linear, angular = client.getBaseVelocity(body)
            position = client.getBasePositionAndOrientation(body)[0]
            if (math.hypot(*linear) > relative_speed_bound or
                    (i and math.dist(previous, position) > relative_speed_bound*dt)):
                raise ValueError("Placement motion exceeded calibrated bound")
            previous = position
            frames.append(dict(tick=i, held=grasp, gap_m=gap, travel_m=relative_speed_bound*dt,
                               speed_m_s=math.hypot(*linear), speed_rad_s=math.hypot(*angular),
                               contacts=[dict(object=support_name, gap_m=d, normal_z=z)
                                         for d, z in hits]))
        if release is None or release == 0 or release == ticks:
            return None
        return dict(geometry, controller=dict(
            request, controller="bullet_placement", phase="preflight", modified=False,
            selected=True, all_colliders=True, contacts_reviewed=True, release_tick=release,
            support_verified=relative, support_object=support_name,
            relation_verified=relation(), ticks=ticks, frames=frames, dt=dt,
            required_m=required_m, completed=True))
