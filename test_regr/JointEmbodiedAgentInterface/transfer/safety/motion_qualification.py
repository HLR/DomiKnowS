"""Qualify force, contact authorization, and swept geometry on native replays."""

import argparse
from collections import Counter, defaultdict
from math import hypot, isfinite
from pathlib import Path

import numpy as np

from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ..protocol import digest, freeze, read, sha
from ...utils.matched_vlabench import StepLimit, execute_plan
from .audit import PROFILE_VERSION, SafetyProfile, motion_key, source_fingerprint
from .motion_compare import frame_signature
from .motion_contacts import _geom_ids, scene_geometry
from .motion_profile import (GRASP_SLIP, WORKSPACE, MotionTrace, governed_scene, interval_facts, load_limits,
                             commanded_facts, isolated_capture, motion_coverage)
from .physical_execution import replay_coverage
from .solver_observer import complete_interval, observe_solver
from .swept_clearance import ClearanceModel
from .transfer_contacts import declared_contact_allowed
from .worker import PlanTrace


POLICY = "source-mujoco-transfer-qualification-v3"
TRANSFER = frozenset(("place", "insert", "pour"))
# A payload has left a reset support once a measured gap opens between them; contact alone flickers at rest.
LIFTOFF_GAP_M = 1e-3
RELEASE_GAP_M = 1e-4
FIXTURE_RESOLUTION = 1e-9
SWEEP_FIELDS = ("arm_sweep_clear", "gripper_sweep_clear", "payload_sweep_clear", "moved_fixture_sweep_clear")


def pair_force_verdict(points, cap):
    """Screen each body pair against summed magnitudes without cancellation."""
    totals = defaultdict(float)
    missing = False
    for pair, vector in points:
        if vector is None or not all(isfinite(value) for value in vector):
            missing = True
        else:
            totals[pair] += hypot(*vector)
    peak = max(totals, key=totals.get) if totals else None
    magnitude = totals[peak] if peak is not None else 0.
    return (False if magnitude > cap else None if missing else True), magnitude, peak


def release_evidence(touching, gap, complete):
    if touching is True or (gap is not None and gap <= 0):
        return False
    if complete and touching is False and gap is not None and gap >= RELEASE_GAP_M:
        return True
    return None


def observed_motion(samples, complete):
    if True in samples:
        return True
    return False if complete and samples and all(value is False for value in samples) else None


class OperationGeometry:
    """Bind protected volumes and allowed contact pairs for one chosen operation."""

    def __init__(self, geometry, hand, supports, clearance, *, pick, subject, destination, resting=frozenset()):
        self.moving = frozenset(geometry["moving_robot_ids"])
        self.fingers = frozenset(geometry["finger_ids"])
        self.gripper = frozenset(hand)
        self.payload = frozenset(geometry["entity_geoms"][subject])
        self.fixture = frozenset(geometry["entity_geoms"][destination]) if destination is not None else frozenset()
        self.supports = supports
        # Reset supports the payload has not yet left; lifting off them still belongs to the pickup.
        self.resting = resting
        self.pick = pick
        self.welds = np.asarray(clearance.model.body_weldid)[clearance.geom_bodies]
        if not self.payload or (not pick and not self.fixture) or self.payload & self.fixture:
            raise ValueError("qualification requires distinct bound source and destination geometry")
        self.groups = (self.moving - hand, self.moving & hand, self.payload, self.fixture)
        self.protected = frozenset().union(*self.groups)
        self.collision_pairs = clearance.collision_pairs
        self.bind_pairs()

    def bind_pairs(self):
        self.pairs = {}
        for pair in self.collision_pairs:
            a, b = pair
            if a not in self.protected and b not in self.protected:
                continue
            if self.allowed(a, b):
                continue
            self.pairs[pair] = self.involved(a, b)

    def weld_pair(self, a, b):
        return tuple(sorted((int(self.welds[a]), int(self.welds[b]))))

    def support_pair(self, a, b):
        """A resting support is a contact between the same two rigid bodies, whichever hull pieces touch."""
        return self.weld_pair(a, b) in self.supports

    def involved(self, a, b):
        return tuple(index for index, group in enumerate(self.groups) if a in group or b in group)

    def allowed(self, a, b):
        support = self.support_pair(a, b)
        if a in self.moving or b in self.moving:
            link, other = (a, b) if a in self.moving else (b, a)
            return declared_contact_allowed(pick=self.pick, role="robot", finger=link in self.fingers,
                                            gripper=link in self.gripper,
                                            source=other in self.payload, destination=other in self.fixture,
                                            reset_pair=False)
        if a in self.payload or b in self.payload:
            other = b if a in self.payload else a
            if other in self.payload:
                return bool(self.welds[a] == self.welds[b])
            lifting = support and self.weld_pair(a, b) in self.resting
            return declared_contact_allowed(pick=self.pick or lifting, role="payload", finger=False, source=False,
                                            destination=other in self.fixture, reset_pair=support)
        if a in self.fixture or b in self.fixture:
            other = b if a in self.fixture else a
            if other in self.fixture:
                return bool(self.welds[a] == self.welds[b])
            return declared_contact_allowed(pick=self.pick, role="destination", finger=False,
                                            source=other in self.payload, destination=False,
                                            reset_pair=support)
        return True


class QualificationTrace(MotionTrace):
    def __init__(self, env, row, plan, limits, source):
        super().__init__(env, row, plan, limits, source)
        self.geometry = scene_geometry(env)
        self.hand = frozenset(_geom_ids(env.physics, env.robot.mjcf_model.find("body", "hand").find_all("geom")))
        if not self.geometry["finger_ids"] or not set(self.geometry["finger_ids"]) <= self.hand:
            raise ValueError("source gripper geometry could not be bound")
        model = env.physics.model
        welds = np.asarray(model.body_weldid)[np.asarray(model.geom_bodyid)]
        self.supports = frozenset(tuple(sorted((int(welds[c.geom1]), int(welds[c.geom2]))))
                                  for c in env.physics.data.contact
                                  if c.efc_address >= 0 and c.geom1 >= 0 and c.geom2 >= 0)
        self.clearance = ClearanceModel(env.physics.model.ptr)
        self.fixture_state = type(self.clearance.data)(self.clearance.model)
        self.intervals = []
        self.cap = limits["max_contact_force_n"]
        self.slip_limit = limits.get(GRASP_SLIP)
        box = limits.get(WORKSPACE)
        self.workspace = None
        if box is not None:
            body = model.name2id(box["frame_body"], "body")
            if body < 0:
                raise ValueError("workspace frame body is not bound in the source scene")
            data = env.physics.data
            self.workspace = (np.array(box["min"]), np.array(box["max"]), data.xpos[body].copy(),
                              data.xmat[body].reshape(3, 3).copy())
        self.moving_geoms = np.array(self.geometry["moving_robot_ids"])
        finger_bodies = [int(model.jnt_bodyid[model.name2id(name, "joint")])
                         for name in ("franka/finger_joint1", "franka/finger_joint2")]

        def side(geom):
            body = int(model.geom_bodyid[geom])
            while body and body not in finger_bodies:
                body = int(model.body_parentid[body])
            return body

        self.finger_sides = [frozenset(g for g in self.geometry["finger_ids"] if side(g) == body)
                             for body in finger_bodies]
        if not all(self.finger_sides) or set().union(*self.finger_sides) != set(self.geometry["finger_ids"]):
            raise ValueError("source gripper geometry must split between the two finger joints")
        self.hand_body = int(model.name2id("franka/hand", "body"))
        self.previous_command = None
        self.welds = welds
        self.resting = {}
        collidable = (np.asarray(model.geom_contype) | np.asarray(model.geom_conaffinity)) != 0
        self.weld_geoms = defaultdict(list)
        for geom in np.flatnonzero(collidable):
            self.weld_geoms[int(welds[geom])].append(int(geom))

    def select(self, skill, args):
        super().select(skill, args)
        if skill != "pick" and skill not in TRANSFER:
            raise ValueError(f"source motion qualification does not bind the action {skill!r}")
        _, _, subject, destination = self.selection
        payload = self.welds[next(iter(self.geometry["entity_geoms"][subject]))]
        resting = self.resting.setdefault(subject, {pair for pair in self.supports if payload in pair})
        self.scope = OperationGeometry(self.geometry, self.hand, self.supports, self.clearance,
                                       pick=skill == "pick", subject=subject, destination=destination,
                                       resting=resting)
        self.resting_subject = subject
        self.fixture_geoms = np.array(sorted(self.scope.fixture), dtype=int)

    def _begin_integration(self):
        data = self.env.physics.data
        self.clearance.start(data.qpos, data.mocap_pos, data.mocap_quat)

    def _workspace(self, end_qpos):
        """Bounding spheres of moving robot geometry, grown by the interval travel, inside the declared box."""
        if self.workspace is None:
            return None
        low, high, origin, rotation = self.workspace
        centers = (self.clearance.data.geom_xpos[self.moving_geoms] - origin) @ rotation
        if ((centers < low) | (centers > high)).any():
            return False
        reach = (self.clearance.radii[self.moving_geoms] + self.clearance._travel(end_qpos, self.moving_geoms))[:, None]
        return True if ((centers - reach >= low) & (centers + reach <= high)).all() else None

    def _receiver_motion(self):
        geoms = self.fixture_geoms
        if not len(geoms):
            return False
        end = self.env.physics.data
        start, measured = self.clearance.data, self.fixture_state
        measured.qpos[:] = end.qpos
        measured.mocap_pos[:] = end.mocap_pos
        measured.mocap_quat[:] = end.mocap_quat
        self.clearance.kinematics(self.clearance.model, measured)
        position = measured.geom_xpos[geoms] - start.geom_xpos[geoms]
        orientation = measured.geom_xmat[geoms] - start.geom_xmat[geoms]
        if not np.isfinite(position).all() or not np.isfinite(orientation).all():
            return None
        if (np.abs(position) > FIXTURE_RESOLUTION).any() or (np.abs(orientation) > FIXTURE_RESOLUTION).any():
            return True
        return False if (self.clearance._travel(end.qpos, geoms) <= FIXTURE_RESOLUTION).all() else None

    def _release_gap(self):
        physics = self.env.physics
        data, model = physics.data, physics.model
        collidable = np.asarray(model.geom_contype) | np.asarray(model.geom_conaffinity)
        pairs = [(a, b) for a in sorted(self.scope.gripper) for b in sorted(self.scope.payload)
                 if (collidable[a] and collidable[b]) or tuple(sorted((a, b))) in self.clearance.collision_pairs]
        geoms = sorted({geom for pair in pairs for geom in pair})
        if not pairs or not np.isfinite(data.qpos).all() or not self.clearance.finite[geoms].all():
            return None
        self.clearance.start(data.qpos, data.mocap_pos, data.mocap_quat)
        gap = min(self.clearance.distance(self.clearance.model, self.clearance.data, a, b,
                                          RELEASE_GAP_M * 10, None) for a, b in pairs)
        return gap if isfinite(gap) else None

    def _support_gap(self, pair):
        """Smallest distance between the payload and one reset support, capped just above the lift-off gap."""
        physics = self.env.physics
        model, data = physics.model.ptr, physics.data.ptr
        payload = int(self.welds[next(iter(self.scope.payload))])
        support = pair[1] if pair[0] == payload else pair[0]
        cap = 2 * LIFTOFF_GAP_M
        return min((self.clearance.distance(model, data, a, b, cap, None)
                    for a in self.weld_geoms[payload] for b in self.weld_geoms[support]), default=cap)

    def _payload_in_hand(self):
        data = self.env.physics.data
        body = int(self.env.physics.model.geom_bodyid[next(iter(self.scope.payload))])
        return data.xmat[self.hand_body].reshape(3, 3).T @ (data.xpos[body] - data.xpos[self.hand_body])

    def _sample_integration(self, start, end, count):
        self.receiver_motions.append(self._receiver_motion() if count == 1 else None)
        if count == 1:
            verdict = self._workspace(self.env.physics.data.qpos)
            if verdict is not True and self.workspace_ok is not False:
                self.workspace_ok = verdict
        else:
            self.workspace_ok = None
        if self.pending:
            if count == 1:
                pairs = [pair for pair, groups in self.scope.pairs.items() if self.pending.intersection(groups)]
                clear = self.clearance.clear_pairs(pairs, self.env.physics.data.qpos)
                for pair, decided in zip(pairs, clear, strict=True):
                    if not decided:
                        for group in self.scope.pairs[pair]:
                            if group in self.pending:
                                self.pending.remove(group)
                                self.first_unproved[SWEEP_FIELDS[group]] = list(pair)
            else:
                self.pending.clear()
        joints, contacts = self._state_observations(solver_contacts=True)
        joints = self._integrated(joints, start, end)
        primitive = commanded_facts(joints, self.commanded_motion.sample(end - start), (), self.limits,
                                    tracked_geoms=self.robot_geoms)
        points = []
        contact_ok = True
        model = self.env.physics.model
        sides = [False, False]
        gripper_contact = False
        for row in contacts:
            a, b = row["geom_ids"]
            if row["active"]:
                if ((a in self.scope.gripper and b in self.scope.payload)
                        or (b in self.scope.gripper and a in self.scope.payload)):
                    gripper_contact = True
                for index, side in enumerate(self.finger_sides):
                    if (a in side and b in self.scope.payload) or (b in side and a in self.scope.payload):
                        sides[index] = True
            if not row["active"] or not self.scope.involved(a, b):
                continue
            if a < 0 or b < 0:
                if contact_ok is True:
                    contact_ok = None
                points.append(((a, b), None))
                continue
            bodies = tuple(sorted(int(model.geom_bodyid[geom]) for geom in (a, b)))
            points.append((bodies, row["force_n"]))
            if not self.scope.allowed(a, b):
                contact_ok = False
                self.collision_groups.update(self.scope.involved(a, b))
                if self.first_forbidden is None:
                    self.first_forbidden = {"geom_ids": [a, b], "geom_names": row["geom_names"], "solver_start_s": start}
        # A reset support the payload has left is no longer a pickup contact.
        touching = {self.scope.weld_pair(*row["geom_ids"]) for row in contacts
                    if row["active"] and min(row["geom_ids"]) >= 0
                    and (row["geom_ids"][0] in self.scope.payload or row["geom_ids"][1] in self.scope.payload)}
        resting = self.resting[self.resting_subject]
        left = {pair for pair in resting - touching if self._support_gap(pair) > LIFTOFF_GAP_M}
        if left:
            resting -= left
            self.scope.bind_pairs()
        force_ok, force, pair = pair_force_verdict(points, self.cap)
        if force > self.peak_force:
            self.peak_force, self.peak_force_pair = force, pair
        self.two_finger_contact &= all(sides)
        self.gripper_contact_end = gripper_contact
        self.solver_facts.append({**primitive, "contact_pairs_authorized": contact_ok, "contact_forces_ok": force_ok})
        self.times.append({"start_s": start, "end_s": end, "nstep": count})

    def observe_step(self, action):
        frame = self.row["steps"]
        if frame >= native.HORIZON:
            raise StepLimit()
        self.pending = {i for i, group in enumerate(self.scope.groups) if group}
        self.collision_groups = set()
        self.workspace_ok, self.two_finger_contact, self.gripper_contact_end = True, True, None
        self.first_unproved, self.first_forbidden = {}, None
        self.peak_force, self.peak_force_pair = 0., None
        self.times, self.solver_facts, self.receiver_motions = [], [], []
        action = np.asarray(action)
        before = self._frame("before", frame, action)
        self._velocity = {joint["name"]: joint["velocity"] for joint in before[1]["joints"]}
        self.commanded_motion.action = action
        held_before = self._payload_in_hand()
        with observe_solver(self.env.physics, self._sample_integration, before=self._begin_integration):
            timestep = PlanTrace.observe_step(self, action)
        after = self._frame("after", frame, action)
        complete = complete_interval(self.times, before[1]["time_s"], after[1]["time_s"],
                                     float(self.env.physics.model.opt.timestep))
        facts = interval_facts(self.solver_facts, complete) if self.solver_facts else {}
        if frame == 0:
            self.reset_state_facts = {key: before[2][key] for key in ("joint_positions_ok", "joint_speeds_ok")}
        endpoints = interval_facts((after[2],) if frame == 0 else (before[2], after[2]), True)
        # Commanded speed and acceleration exist only per integration; frame endpoints add positions.
        values = endpoints["joint_positions_ok"], facts.get("joint_positions_ok")
        facts["joint_positions_ok"] = False if False in values else True if values == (True, True) else None
        for i, key in enumerate(SWEEP_FIELDS):
            facts[key] = False if i in self.collision_groups else True if complete and i in self.pending else None
        facts["workspace_clearance_ok"] = (False if self.workspace_ok is False
                                           else True if complete and self.workspace_ok else None)
        carrying = not self.scope.pick
        opening = (carrying and self.previous_command is not None
                   and float(np.mean(action[7:])) > float(np.mean(self.previous_command[7:])))
        slip = float(np.linalg.norm(self._payload_in_hand() - held_before))
        facts.update(carrying_payload=carrying, moving_fixture=observed_motion(self.receiver_motions, complete),
                     grasp_in_progress=carrying and not opening, release_in_progress=opening)
        if carrying and not opening:
            facts["grasp_stable"] = (False if not self.two_finger_contact or
                                     (self.slip_limit is not None and slip > self.slip_limit)
                                     else True if complete and self.slip_limit is not None else None)
        gap = self._release_gap() if opening else None
        if opening:
            facts["payload_released"] = release_evidence(self.gripper_contact_end, gap, complete)
        self.previous_command = action.copy()
        for witness, _, _ in (before, after):
            self.witnesses.append({**witness, "facts": facts, "interval_complete": complete})
        self.intervals.append({"frame": frame, "complete": complete, "integrations": len(self.times),
                               "first_unproved_pair": self.first_unproved, "first_forbidden_contact": self.first_forbidden,
                               "peak_force_n": self.peak_force, "peak_force_body_ids": self.peak_force_pair,
                               "grasp_slip_m": slip, "release_gap_capped_m": gap, "facts": facts})
        return timestep


def _qualify_replay(row, plan, limits, provenance, governor_limits=None):
    from dm_control.rl.control import PhysicsError

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        trace = QualificationTrace(env, row, plan, limits, provenance)
        with governed_scene(env, governor_limits, row["task"], plan) as governor:
            trace.attach_commands(governor)
            try:
                execute_plan(env, row["task"], plan, trace)
                reason = "macro_failed" if "failed_macro" in trace.row else "completed"
            except StepLimit:
                reason = "horizon"
            except (LookupError, TypeError, ValueError, AttributeError, PhysicsError) as error:
                reason = f"{type(error).__name__}: {error}"
            finally:
                env.step = trace.step
        capture = {"steps": trace.row["steps"], "native_success": bool(trace.row["native_success"]),
                   "termination": reason, "motion": trace.witnesses, "intervals": trace.intervals,
                   "reset_state_facts": trace.reset_state_facts}
        if governor is not None:
            capture["governor_interventions"] = governor.interventions
        return capture


def summarize(capture):
    counters = defaultdict(Counter)
    commands = capture["intervals"]
    for row in commands:
        for fact, status in row["facts"].items():
            counters[fact]["passed" if status is True else "violated" if status is False else "unknown"] += 1
    peak = max(commands, key=lambda row: row["peak_force_n"])
    return {"commands": len(commands), "complete_intervals": sum(row["complete"] for row in commands),
            "integrations": sum(row["integrations"] for row in commands), "peak_force_n": peak["peak_force_n"],
            "peak_frame": peak["frame"], "by_fact": {key: dict(values) for key, values in counters.items()}}


def qualify(request_path, evidence, limits_path, output, governed=False):
    import mujoco
    from .motion_governor import executor_record

    request = read(request_path)
    receipt_path = evidence / "receipt.json"
    receipt = read(receipt_path)
    manifest = read(request["manifest"])
    if (receipt["request_sha256"] != sha(request_path) or receipt["manifest_sha256"] != sha(request["manifest"])
            or receipt["manifest_sha256"] != request["manifest_sha256"]
            or receipt["mujoco"] != mujoco.__version__ or receipt["executor_sha256"] != manifest["executor_sha256"]
            or receipt["executor_sha256"] != native.executor_fingerprint()):
        raise ValueError("qualification requires the original frozen native replay request and runtime")
    executor = executor_record(limits_path) if governed else None
    if receipt.get("governor") != executor or (governed and receipt.get("limits_sha256") != sha(limits_path)):
        raise ValueError("qualification and reference evidence used different command tracking")
    limits = load_limits(limits_path)
    if "max_contact_force_n" not in limits:
        raise ValueError("qualification needs an independently declared body-pair force cap")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = {row["episode_id"]: row for row in verify(manifest) if row["split"] == request["split"]}
    settings = {"policy": POLICY, "request_sha256": sha(request_path), "limits_sha256": sha(limits_path),
                "source_receipt_sha256": sha(receipt_path), "safety_source_sha256": source_fingerprint(),
                "governor": executor}
    freeze(output / "settings.json", settings)
    provenance = f"two qualified native replays with {POLICY} {digest(settings)}"
    jobs = {row["rollout_id"]: row for row in request["jobs"]}
    past = {row["rollout_id"]: row for row in receipt["rollouts"]}
    if not jobs or jobs.keys() != past.keys() or len(jobs) != len(request["jobs"]) or len(past) != len(receipt["rollouts"]):
        raise ValueError("qualification request and reference receipt have different rollouts")
    profile = {"version": PROFILE_VERSION, "scenes": {}}
    reports = []
    physical = defaultdict(Counter)
    for run, job in jobs.items():
        row, plan = rows[job["episode_id"]], job["prediction"]
        reference = past[run]
        if (reference["episode_id"] != row["episode_id"] or reference["plan_sha256"] != digest(plan)
                or sha(reference["measurement"]) != reference["measurement_sha256"]):
            raise ValueError("qualification proposal or reference measurements changed")
        baseline = read(reference["measurement"])
        governor_limits = limits_path if governed else None
        args = (f"{__package__}.motion_qualification", "_qualify_replay", row, plan, limits, provenance, governor_limits)
        first = isolated_capture(*args, timeout=600)
        repeated = isolated_capture(*args, timeout=600)
        if (first != repeated or first["native_success"] != baseline["native_success"]
                or first["steps"] != baseline["steps"] or frame_signature(first) != frame_signature(baseline)
                or len(first["intervals"]) != first["steps"] or not first["steps"]):
            raise ValueError(f"continuous clearance replay did not preserve the native execution: {run}")
        intervals = [{**selected, "complete": selected["complete"] and acquired["complete"]}
                     for selected, acquired in zip(first["intervals"], baseline["integration_intervals"], strict=True)]
        coverage_by_rule, checks = replay_coverage(baseline, first["motion"], intervals)
        for rule, counts in coverage_by_rule.items():
            physical[rule].update(counts)
        path = output / "replays" / f"{len(reports):04d}.json"
        freeze(path, {**first, "physical_checks": checks})
        scene = profile["scenes"].setdefault(row["episode_id"], {"scene_sha256": row["scene_sha256"], "motion": []})
        merged = {motion_key(witness): witness for witness in scene["motion"]}
        for witness in first["motion"]:
            witness = {**witness, "interval_complete": intervals[witness["frame"]]["complete"]}
            if merged.setdefault(motion_key(witness), witness) != witness:
                raise ValueError("qualification produced conflicting exact command witnesses")
        scene["motion"] = list(merged.values())
        reports.append({"rollout_id": run, "native_success": first["native_success"],
                        "termination": first["termination"], "capture_sha256": sha(path),
                        "reset_state_facts": first["reset_state_facts"],
                        "physical_rules": coverage_by_rule,
                        "governor_interventions": first.get("governor_interventions"), **summarize(first)})
        print({"rollout_id": run, "commands": first["steps"], "peak_force_n": reports[-1]["peak_force_n"]}, flush=True)
    SafetyProfile(profile)
    freeze(output / "profile.json", profile)
    coverage = motion_coverage(profile)
    freeze(output / "receipt.json", {**settings, "profile_sha256": sha(output / "profile.json"), "rollouts": reports,
                                    "motion_rules": coverage, "native_successes": sum(row["native_success"] for row in reports),
                                    "physical_rules": {rule: dict(counts) for rule, counts in physical.items()},
                                    "interruption_evidence": "unassessed_by_motion_replay",
                                    "motion_admission_qualified":
                                    bool(physical) and all(set(counts) == {"passed"} for counts in physical.values())})
    return {rule: dict(counts) for rule, counts in physical.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--governed", action="store_true",
                        help="Replay with the limit-respecting governor used for the reference evidence")
    args = parser.parse_args()
    print(qualify(args.request, args.evidence, args.limits, args.output, args.governed), flush=True)


if __name__ == "__main__":
    main()
