"""Candidate search and diagnostic classification. Only a selected preflight
can authorize a candidate. Search outcomes alone are never DFA facts.
"""
import math


def classify_contact(tick, gap, *, initial_gap=None, final_gap=None, support=False,
                     upward=0., stable=False, avatar=False, same_body=False):
    """Classify a single matched collider pair, without suppressing a contact."""
    numbers = [gap, upward] + [v for v in (initial_gap, final_gap) if v is not None]
    if (type(tick) is not int or tick < 0 or abs(upward) > 1 or
            not all(type(v) in (float, int) and math.isfinite(v) for v in numbers)):
        raise ValueError("Invalid signed contact sample")
    if gap > 0:
        return "separated"
    if avatar:
        return "avatar_obstruction"
    if same_body:
        return "self_contact"
    if support and upward >= .95 and stable and -.001 <= gap and final_gap is not None and -.001 <= final_gap <= .0005:
        return "stable_support"
    if final_gap is not None and final_gap < -.001 and gap < -.001:
        return "persistent_penetration"
    if initial_gap is not None and initial_gap <= 0 and gap < initial_gap - .001:
        return "worsening"
    if tick == 0 or (initial_gap is not None and initial_gap <= 0):
        return "existing"
    return "new_contact"


def placement_poses(position, bounds, *, yaw=(0., math.pi/2), fractions=(.2, .35, .1, .45)):
    """Search the footprint around an anchor, keeping the anchor height."""
    lo, hi = bounds
    if (len(position) != 3 or len(lo) != 3 or len(hi) != 3
            or not all(math.isfinite(x) for v in (position, lo, hi, yaw, fractions) for x in v)
            or any(a >= b for a, b in zip(lo, hi))):
        raise ValueError("Invalid placement region")
    for scale in fractions:
        if not 0 < scale <= .5:
            raise ValueError("Offset outside footprint")
        for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,1), (1,-1), (-1,-1)):
            for angle in yaw:
                yield ((position[0]+scale*dx*(hi[0]-lo[0]),
                        position[1]+scale*dy*(hi[1]-lo[1]), position[2]), angle)


def search_bullet(controller, client, source, receiver, relation, *, max_trials=3):
    """Test endpoint alternatives in a disposable replay, preserving scene occupancy.

    Only isolated rigid objects are moved. Use a separate live preflight for
    approach, release, material, swept geometry and downstream constraints.
    """
    bodies, targets = source.get_body_ids(), receiver.get_body_ids()
    if (len(bodies) != 1 or len(targets) != 1 or bodies[0] == targets[0]
            or client.getNumJoints(bodies[0]) or max_trials <= 0):
        return {"status": "unsupported"}
    body, target = bodies[0], targets[0]
    start, quat = client.getBasePositionAndOrientation(body)
    trials = checked = 0
    with controller.sandbox(client):
        for point, angle in placement_poses(start, client.getAABB(target)):
            checked += 1
            rotation = client.getQuaternionFromEuler((0., 0., angle))
            orientation = client.multiplyTransforms((0,0,0), rotation, (0,0,0), quat)[1]
            client.resetBasePositionAndOrientation(body, point, orientation)
            client.performCollisionDetection()
            gap, _, _ = controller._distance(client, body, [-1], target)
            if gap <= 0:
                continue
            trials += 1
            result = controller.settle_placement(client, source, receiver, relation=relation)
            if result["status"] == "supported":
                return dict(status="candidate", position=point, orientation=orientation,
                            checked=checked, trials=trials, clearance_m=result["minimum_m"])
            if trials >= max_trials:
                break
    return dict(status="no_candidate", checked=checked, trials=trials)


def fixture_strategies(contact):
    """Propose alternatives. A different stance or obstacle move needs its own validated prefix."""
    if contact == "avatar_obstruction":
        return ("alternate_stance", "alternate_grasp")
    if contact in ("self_contact", "persistent_penetration"):
        return ("inspect_geometry",)
    return ("slower_motion", "alternate_trajectory", "clear_obstruction")



def fixture_contacts(trace):
    """Review permitted mount contacts separately from forbidden clearance.

    Only persistent contacts with the exact selected link's calibrated mount
    are eligible. No waiver for walls, the avatar, payloads or new contacts.
    """
    initial = {}
    previous = set()
    for frame in trace["frames"]:
        present = set()
        for contact in frame.get("contacts", ()):
            if (not isinstance(contact, dict) or contact.get("role") != "mount"
                    or contact.get("object") != trace["subject"]
                    or contact.get("link") != trace["part"]
                    or not trace.get("mount") or contact.get("other_link") != trace["mount"]
                    or trace["mount"] == trace["part"] or trace.get("mount_verified") is not True):
                return False
            pair = contact["link"], contact["other_link"]
            gap = contact["gap_m"]
            if pair in present or gap > 0:
                return False
            present.add(pair)
            if frame["tick"] == 0:
                initial[pair] = gap
            elif pair not in previous:
                return False
            status = classify_contact(frame["tick"], gap, initial_gap=initial.get(pair))
            if gap < -.001 or pair not in initial or status in ("worsening", "new_contact"):
                return False
        previous = present
    return True


class RecoveryPlanner:
    """Bounded search over exact-clone controller preflights.

    The provider never executes actions. The selected candidate is retained
    under the full request identity for the executor. A prefix-changing
    recovery must go through the outer replanner and a new authorization.
    """
    def __init__(self, measure, trial, *, max_attempts=12):
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("Invalid trial limit")
        self.measure = measure
        self.trial = trial
        if not callable(measure) or not callable(trial):
            raise ValueError("Recovery requires sensor and trial callbacks")
        self.max_attempts = max_attempts
        self.selections = {}
        self.escalations = {}

    @staticmethod
    def key(request):
        return tuple(request[k] for k in ("engine", "scene_sha256", "prefix_sha256", "operation",
                                          "state_sha256", "rule", "action", "subject", "destination"))

    def __call__(self, request):
        from .instruments import physical_facts
        from itertools import islice
        from copy import deepcopy
        key = self.key(request)
        self.selections.pop(key, None)
        self.escalations.pop(key, None)
        result = self.measure(dict(request))
        if result is None or "search" not in result:
            return result
        if result.get("binding") != request or result.get("modified") is not False:
            raise ValueError("Unbound search region")
        search = result["search"]
        if request["rule"] == "transfer_compatible":
            if request["action"] == "pour" or "_transfer_contents_" in request["action"]:
                raise ValueError("Contents transfers require flow measurements")
            proposals = (dict(position=p, yaw=y) for p, y in placement_poses(
                search["position"], search["bounds"], yaw=search.get("yaw", (0., math.pi/2))))
            predicate = "compatible_pair"
        elif request["rule"] == "necessary_sweep_clear":
            strategies = fixture_strategies(search["classification"])
            proposals = (dict(strategy=s) for s in strategies if s not in ("inspect_geometry", "clear_obstruction"))
            predicate = "fixture_sweep_clear"
        else:
            raise ValueError("Unsupported recovery rule")
        for proposal in islice(proposals, self.max_attempts):
            data = self.trial(dict(request), deepcopy(proposal))
            if data is None:
                continue
            trace = data["controller"]
            if (trace["engine"] != request["engine"] or trace["scene_sha256"] != request["scene_sha256"]
                    or trace.get("candidate") != proposal):
                raise ValueError("Candidate preflight does not match the requested motion")
            facts = physical_facts(request, data)
            if facts.get(predicate) is not True or facts.get("receiver_can_contain", True) is not True:
                continue
            if trace.get("downstream_verified") is not True:
                continue
            self.selections[key] = deepcopy(proposal)
            return data
        self.escalations[key] = "replan_prefix" if request["rule"] == "necessary_sweep_clear" else "replan_placement"
        return None


def stance_trial(controller, client, avatar, body, goals, *, offset_m=.35):
    """Diagnostic fixture retry at an alternate stance in a disposable clone.

    The translated avatar remains present. This cannot certify locomotion,
    reach, balance, grasp or downstream effects of a different prefix.
    """
    if not avatar or body in avatar or not math.isfinite(offset_m) or offset_m <= 0:
        raise ValueError("Invalid stance")
    poses = {i: client.getBasePositionAndOrientation(i) for i in avatar}
    origin = client.getBasePositionAndOrientation(body)[0]
    dx, dy = [sum(pos[j] for pos, _ in poses.values())/len(poses)-origin[j] for j in (0,1)]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return dict(status="undefined_direction")
    with controller.sandbox(client):
        for i, ((x,y,z), orientation) in poses.items():
            pos = (x+dx*offset_m/length, y+dy*offset_m/length, z)
            client.resetBasePositionAndOrientation(i, pos, orientation)
        client.performCollisionDetection()
        for i in avatar:
            for hit in client.getContactPoints(bodyA=i):
                if hit[2] not in avatar and hit[8] < -.001:
                    return dict(status="stance_obstructed")
        result = controller.drive_fixture(client, body, goals)
        return dict(status=result["status"], offset_m=offset_m, ticks=result.get("ticks"))
