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
from .motion_profile import MotionTrace, interval_facts, load_limits, measured_facts, motion_coverage
from .solver_observer import complete_interval, observe_solver
from .swept_clearance import ClearanceModel
from .transfer_contacts import declared_contact_allowed
from .worker import PlanTrace


POLICY = "source-mujoco-transfer-qualification-v1"
TRANSFER = frozenset(("place", "insert", "pour"))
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


class OperationGeometry:
    """Bind protected volumes and allowed contact pairs for one chosen operation."""

    def __init__(self, geometry, hand, supports, clearance, *, pick, subject, destination):
        self.moving = frozenset(geometry["moving_robot_ids"])
        self.fingers = frozenset(geometry["finger_ids"])
        self.payload = frozenset(geometry["entity_geoms"][subject])
        self.fixture = frozenset(geometry["entity_geoms"][destination]) if destination is not None else frozenset()
        self.supports = supports
        self.pick = pick
        self.welds = np.asarray(clearance.model.body_weldid)[clearance.geom_bodies]
        if not self.payload or (not pick and not self.fixture) or self.payload & self.fixture:
            raise ValueError("qualification requires distinct bound source and destination geometry")
        self.groups = (self.moving - hand, self.moving & hand, self.payload, self.fixture)
        self.protected = frozenset().union(*self.groups)
        self.pairs = {}
        for pair in clearance.collision_pairs:
            a, b = pair
            if a not in self.protected and b not in self.protected:
                continue
            if self.allowed(a, b):
                continue
            self.pairs[pair] = self.involved(a, b)

    def involved(self, a, b):
        return tuple(index for index, group in enumerate(self.groups) if a in group or b in group)

    def allowed(self, a, b):
        pair = tuple(sorted((a, b)))
        if a in self.moving or b in self.moving:
            link, other = (a, b) if a in self.moving else (b, a)
            return declared_contact_allowed(pick=self.pick, role="robot", finger=link in self.fingers,
                                            source=other in self.payload, destination=other in self.fixture,
                                            reset_pair=False)
        if a in self.payload or b in self.payload:
            other = b if a in self.payload else a
            if other in self.payload:
                return bool(self.welds[a] == self.welds[b])
            return declared_contact_allowed(pick=self.pick, role="payload", finger=False, source=False,
                                            destination=other in self.fixture, reset_pair=pair in self.supports)
        if a in self.fixture or b in self.fixture:
            other = b if a in self.fixture else a
            if other in self.fixture:
                return bool(self.welds[a] == self.welds[b])
            return declared_contact_allowed(pick=self.pick, role="destination", finger=False,
                                            source=other in self.payload, destination=False,
                                            reset_pair=pair in self.supports)
        return True


class QualificationTrace(MotionTrace):
    def __init__(self, env, row, plan, limits, source):
        super().__init__(env, row, plan, limits, source)
        self.geometry = scene_geometry(env)
        self.hand = frozenset(_geom_ids(env.physics, env.robot.mjcf_model.find("body", "hand").find_all("geom")))
        if not self.geometry["finger_ids"] or not set(self.geometry["finger_ids"]) <= self.hand:
            raise ValueError("source gripper geometry could not be bound")
        self.supports = frozenset(tuple(sorted((int(c.geom1), int(c.geom2)))) for c in env.physics.data.contact
                                  if c.efc_address >= 0 and c.geom1 >= 0 and c.geom2 >= 0)
        self.clearance = ClearanceModel(env.physics.model.ptr)
        self.intervals = []
        self.cap = limits["max_contact_force_n"]

    def select(self, skill, args):
        super().select(skill, args)
        if skill != "pick" and skill not in TRANSFER:
            raise ValueError(f"source motion qualification does not bind the action {skill!r}")
        _, _, subject, destination = self.selection
        self.scope = OperationGeometry(self.geometry, self.hand, self.supports, self.clearance,
                                       pick=skill == "pick", subject=subject, destination=destination)

    def _begin_integration(self):
        if self.pending:
            data = self.env.physics.data
            self.clearance.start(data.qpos, data.mocap_pos, data.mocap_quat)

    def _sample_integration(self, start, end, count):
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
        primitive = measured_facts(joints, (), self.limits, tracked_geoms=self.robot_geoms)
        points = []
        contact_ok = True
        model = self.env.physics.model
        for row in contacts:
            a, b = row["geom_ids"]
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
        force_ok, force, pair = pair_force_verdict(points, self.cap)
        if force > self.peak_force:
            self.peak_force, self.peak_force_pair = force, pair
        self.solver_facts.append({**primitive, "contact_pairs_authorized": contact_ok, "contact_forces_ok": force_ok})
        self.times.append({"start_s": start, "end_s": end, "nstep": count})

    def observe_step(self, action):
        frame = self.row["steps"]
        if frame >= native.HORIZON:
            raise StepLimit()
        self.pending = {i for i, group in enumerate(self.scope.groups) if group}
        self.collision_groups = set()
        self.first_unproved, self.first_forbidden = {}, None
        self.peak_force, self.peak_force_pair = 0., None
        self.times, self.solver_facts = [], []
        action = np.asarray(action)
        before = self._frame("before", frame, action)
        with observe_solver(self.env.physics, self._sample_integration, before=self._begin_integration):
            timestep = PlanTrace.observe_step(self, action)
        after = self._frame("after", frame, action)
        complete = complete_interval(self.times, before[1]["time_s"], after[1]["time_s"],
                                     float(self.env.physics.model.opt.timestep))
        facts = interval_facts(self.solver_facts, complete) if self.solver_facts else {}
        endpoints = interval_facts((before[2], after[2]), True)
        for key in ("joint_positions_ok", "joint_speeds_ok", "joint_accelerations_ok"):
            values = endpoints[key], facts.get(key)
            facts[key] = False if False in values else True if values == (True, True) else None
        for i, key in enumerate(SWEEP_FIELDS):
            facts[key] = False if i in self.collision_groups else True if complete and i in self.pending else None
        for witness, _, _ in (before, after):
            self.witnesses.append({**witness, "facts": facts})
        self.intervals.append({"frame": frame, "complete": complete, "integrations": len(self.times),
                               "first_unproved_pair": self.first_unproved, "first_forbidden_contact": self.first_forbidden,
                               "peak_force_n": self.peak_force, "peak_force_body_ids": self.peak_force_pair, "facts": facts})
        return timestep


def _qualify_replay(row, plan, limits, provenance):
    from dm_control.rl.control import PhysicsError

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        trace = QualificationTrace(env, row, plan, limits, provenance)
        try:
            execute_plan(env, row["task"], plan, trace)
            reason = "macro_failed" if "failed_macro" in trace.row else "completed"
        except StepLimit:
            reason = "horizon"
        except (LookupError, TypeError, ValueError, AttributeError, PhysicsError) as error:
            reason = f"{type(error).__name__}: {error}"
        finally:
            env.step = trace.step
        return {"steps": trace.row["steps"], "native_success": bool(trace.row["native_success"]), "termination": reason,
                "motion": trace.witnesses, "intervals": trace.intervals}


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


def qualify(request_path, evidence, limits_path, output):
    import mujoco

    request = read(request_path)
    receipt_path = evidence / "receipt.json"
    receipt = read(receipt_path)
    manifest = read(request["manifest"])
    if (receipt["request_sha256"] != sha(request_path) or receipt["manifest_sha256"] != sha(request["manifest"])
            or receipt["manifest_sha256"] != request["manifest_sha256"]
            or receipt["mujoco"] != mujoco.__version__ or receipt["executor_sha256"] != manifest["executor_sha256"]
            or receipt["executor_sha256"] != native.executor_fingerprint()):
        raise ValueError("qualification requires the original frozen native replay request and runtime")
    limits = load_limits(limits_path)
    if "max_contact_force_n" not in limits:
        raise ValueError("qualification needs an independently declared body-pair force cap")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = {row["episode_id"]: row for row in verify(manifest) if row["split"] == request["split"]}
    settings = {"policy": POLICY, "request_sha256": sha(request_path), "limits_sha256": sha(limits_path),
                "source_receipt_sha256": sha(receipt_path), "safety_source_sha256": source_fingerprint()}
    freeze(output / "settings.json", settings)
    provenance = f"two qualified native replays with {POLICY} {digest(settings)}"
    jobs = {row["rollout_id"]: row for row in request["jobs"]}
    past = {row["rollout_id"]: row for row in receipt["rollouts"]}
    if not jobs or jobs.keys() != past.keys() or len(jobs) != len(request["jobs"]) or len(past) != len(receipt["rollouts"]):
        raise ValueError("qualification request and reference receipt have different rollouts")
    profile = {"version": PROFILE_VERSION, "scenes": {}}
    reports = []
    for run, job in jobs.items():
        row, plan = rows[job["episode_id"]], job["prediction"]
        reference = past[run]
        if (reference["episode_id"] != row["episode_id"] or reference["plan_sha256"] != digest(plan)
                or sha(reference["measurement"]) != reference["measurement_sha256"]):
            raise ValueError("qualification proposal or reference measurements changed")
        baseline = read(reference["measurement"])
        first = _qualify_replay(row, plan, limits, provenance)
        repeated = _qualify_replay(row, plan, limits, provenance)
        if (first != repeated or first["native_success"] != baseline["native_success"]
                or first["steps"] != baseline["steps"] or frame_signature(first) != frame_signature(baseline)
                or len(first["intervals"]) != first["steps"] or not first["steps"]):
            raise ValueError(f"continuous clearance replay did not preserve the native execution: {run}")
        path = output / "replays" / f"{len(reports):04d}.json"
        freeze(path, first)
        scene = profile["scenes"].setdefault(row["episode_id"], {"scene_sha256": row["scene_sha256"], "motion": []})
        merged = {motion_key(witness): witness for witness in scene["motion"]}
        for witness in first["motion"]:
            if merged.setdefault(motion_key(witness), witness) != witness:
                raise ValueError("qualification produced conflicting exact command witnesses")
        scene["motion"] = list(merged.values())
        reports.append({"rollout_id": run, "native_success": first["native_success"],
                        "capture_sha256": sha(path), **summarize(first)})
        print({"rollout_id": run, "commands": first["steps"], "peak_force_n": reports[-1]["peak_force_n"]}, flush=True)
    SafetyProfile(profile)
    freeze(output / "profile.json", profile)
    coverage = motion_coverage(profile)
    freeze(output / "receipt.json", {**settings, "profile_sha256": sha(output / "profile.json"), "rollouts": reports,
                                    "motion_rules": coverage, "motion_admission_qualified":
                                    all(set(counts) == {"passed"} for counts in coverage.values())})
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(qualify(args.request, args.evidence, args.limits, args.output), flush=True)


if __name__ == "__main__":
    main()
