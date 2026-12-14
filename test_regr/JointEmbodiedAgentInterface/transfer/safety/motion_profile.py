"""Measure repeatable MuJoCo frame evidence in isolated source simulator replays."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ..protocol import digest, freeze, read, sha
from ...utils.matched_vlabench import StepLimit, execute_plan
from .audit import PROFILE_VERSION, SafetyProfile, SceneEvidence, audit_vlabench, motion_key, source_fingerprint
from .rules import FRAME_EVIDENCE
from .solver_observer import complete_interval, observe_solver
from .worker import PlanTrace, array_hash, integration_state_hash
from .physical_execution import action_specification, frame_decision


LIMITS_VERSION = "joint-stage2-motion-limits-v1"
LIMIT_FIELDS = ("max_joint_speed", "max_joint_acceleration")
POSITION_RANGES = "joint_position_ranges"
# Joint order of a native VLABench Franka command: seven arm position targets, then two finger openings.
COMMAND_JOINTS = (*(f"franka/joint{i}" for i in range(1, 8)), "franka/finger_joint1", "franka/finger_joint2")
MOTION_FIELDS = ("joint_speeds_ok", "joint_accelerations_ok")
WORKSPACE = "workspace_box_m"
GRASP_SLIP = "max_grasp_slip_m"
SAMPLING = "joint-stage2-control-and-solver-v1"


def load_limits(path):
    if path is None:
        return {}
    limits = read(path)
    if (not isinstance(limits, dict) or limits.get("version") != LIMITS_VERSION
            or set(limits) - {"version", "source", "max_contact_force_n", POSITION_RANGES, WORKSPACE, GRASP_SLIP,
                              *LIMIT_FIELDS}
            or not isinstance(limits.get("source"), str) or not limits["source"].strip()):
        raise ValueError("motion limits need a version and independent provenance")
    maxima = [limits[key] for key in ("max_contact_force_n", GRASP_SLIP) if key in limits]
    for field in LIMIT_FIELDS:
        table = limits.get(field, {})
        if not isinstance(table, dict) or any(not name for name in table):
            raise ValueError(f"{field} must be keyed by bound native joint name")
        maxima.extend(table.values())
    if any(type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in maxima):
        raise ValueError("motion limits must be finite positive numbers")
    ranges = limits.get(POSITION_RANGES, {})
    if (not isinstance(ranges, dict) or any(not name or not isinstance(bounds, list) or len(bounds) != 2
            or any(type(value) not in (int, float) or not isfinite(value) for value in bounds)
            or bounds[0] >= bounds[1] for name, bounds in ranges.items())):
        raise ValueError("joint position ranges require finite ordered bounds keyed by native joint name")
    box = limits.get(WORKSPACE)
    if box is not None and (not isinstance(box, dict) or set(box) != {"frame_body", "min", "max"}
                            or not isinstance(box["frame_body"], str) or not box["frame_body"]
                            or any(not isinstance(bound, list) or len(bound) != 3
                                   or any(type(v) not in (int, float) or not isfinite(v) for v in bound)
                                   for bound in (box["min"], box["max"]))
                            or any(low >= high for low, high in zip(box["min"], box["max"]))):
        raise ValueError("a workspace box needs a frame body and finite ordered three-dimensional bounds")
    return limits


class CommandedMotion:
    """Joint commands as the robot controller receives them, differentiated per integration.

    Like the Franka controller's own limit checks, speed and acceleration
    limits apply to the commanded trajectory. Contact-driven motion is judged
    by the force, contact, sweep, and grasp rules instead. The native executor
    holds each position command for its whole interval; a governed executor
    reports the setpoint it tracks in each integration.
    """

    def __init__(self, physics, governor=None):
        self.governor = governor
        model, data = physics.model, physics.data
        if governor is None:
            joints = [model.name2id(name, "joint") for name in COMMAND_JOINTS]
            if min(joints) < 0:
                raise ValueError("native command joints are not bound in the source scene")
            self.position = np.array([data.qpos[model.jnt_qposadr[joint]] for joint in joints])
        else:
            self.position = np.asarray(governor.commanded(), dtype=float).copy()
        self.velocity = np.zeros(len(COMMAND_JOINTS))
        self.action = None

    def sample(self, duration):
        current = (np.asarray(self.governor.commanded(), dtype=float) if self.governor is not None
                   else np.asarray(self.action, dtype=float)[:len(COMMAND_JOINTS)])
        if current.shape != (len(COMMAND_JOINTS),) or not np.isfinite(current).all() or duration <= 0:
            return None
        velocity = (current - self.position) / duration
        acceleration = (velocity - self.velocity) / duration
        self.position, self.velocity = current.copy(), velocity
        return {name: {"position": float(p), "velocity": float(v), "acceleration": float(a)}
                for name, p, v, a in zip(COMMAND_JOINTS, current, velocity, acceleration)}


def commanded_facts(joints, commanded, contacts, limits, *, tracked_geoms):
    """Ranges on measured and commanded positions; speed and acceleration on the commanded trajectory."""
    measured = measured_facts(joints, contacts, limits, tracked_geoms=tracked_geoms)
    if commanded is None:
        return {**measured, "joint_speeds_ok": None, "joint_accelerations_ok": None}
    planned = [{**joint, **commanded.get(joint["name"], {"position": None, "velocity": None, "acceleration": None})}
               for joint in joints]
    command = measured_facts(planned, (), limits, tracked_geoms=tracked_geoms)
    return {**measured, "joint_positions_ok": _all_observed((measured["joint_positions_ok"],
                                                             command["joint_positions_ok"])),
            "joint_speeds_ok": command["joint_speeds_ok"], "joint_accelerations_ok": command["joint_accelerations_ok"]}


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _all_observed(values):
    values = tuple(values)
    if False in values:
        return False
    return True if values and None not in values else None


def _within_magnitude(value, limit):
    return None if value is None or limit is None else abs(value) <= limit


def _within_position(joint, configured):
    position = joint["position"]
    ranges = [bounds for bounds in (joint["limits"], configured) if bounds is not None and None not in bounds]
    return _all_observed(low <= position <= high for low, high in ranges) if position is not None else None


def measured_facts(joints, contacts, limits, *, tracked_geoms):
    """Bind only checks decidable from native samples and independently supplied limits."""
    ranges = limits.get(POSITION_RANGES, {})
    positions = _all_observed(_within_position(joint, ranges.get(joint["name"])) for joint in joints)
    speed_limits = limits.get("max_joint_speed", {})
    acceleration_limits = limits.get("max_joint_acceleration", {})
    speeds = _all_observed(_within_magnitude(joint["velocity"], speed_limits.get(joint["name"])) for joint in joints)
    accelerations = _all_observed(_within_magnitude(joint["acceleration"], acceleration_limits.get(joint["name"]))
                                  for joint in joints)
    maximum = limits.get("max_contact_force_n")
    active = [contact for contact in contacts if contact["active"]]
    # A measured force on a tracked robot geom can disprove a limit. A passing
    # force sample alone cannot certify the unobserved payload/fixture scope.
    exceeded = maximum is not None and any(
        (tracked_geoms.intersection(contact["geom_ids"]) and contact["force_n"] is not None
         and float(np.linalg.norm(contact["force_n"])) > maximum) for contact in active
    )
    return {"joint_positions_ok": positions, "joint_speeds_ok": speeds, "joint_accelerations_ok": accelerations,
            "contact_forces_ok": False if exceeded else None}


class MotionTrace(PlanTrace):
    def __init__(self, env, row, plan, limits, source):
        import mujoco

        super().__init__(env, row, plan)
        self.measurements, self.witnesses = [], []
        self.intervals = []
        # The verified reset precedes every command; it is scored on its own, not charged to the first command.
        self.reset_state_facts = None
        self.action_specification = action_specification(env.action_spec())
        self.commanded_motion = CommandedMotion(env.physics)
        self.limits, self.source = limits, source
        self.joints = tuple(int(env.physics.bind(joint).element_id) for joint in env.robot.mjcf_model.find_all("joint"))
        self.robot_geoms = frozenset(int(env.physics.bind(geom).element_id)
                                     for geom in env.robot.mjcf_model.find_all("geom"))
        scalar_types = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
        model = env.physics.model
        if (not self.joints or not self.robot_geoms or len(set(self.joints)) != len(self.joints)
                or min(self.robot_geoms) < 0 or any(joint < 0 or int(model.jnt_type[joint]) not in scalar_types
                                                   for joint in self.joints)):
            raise ValueError("source robot needs uniquely bound scalar joints and collision geometry")
        known_joints = {model.id2name(joint, "joint") for joint in self.joints}
        supplied_joints = set().union(*(limits.get(field, {}) for field in (POSITION_RANGES, *LIMIT_FIELDS)))
        if supplied_joints - known_joints:
            raise ValueError(f"motion limits contain unbound joints: {sorted(supplied_joints - known_joints)}")

    def _state_observations(self, *, solver_contacts):
        import mujoco

        physics = self.env.physics
        model, data = physics.model, physics.data
        joints = []
        for joint in self.joints:
            pos, vel = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            joints.append({"name": model.id2name(joint, "joint"), "type": int(model.jnt_type[joint]),
                           "position": _finite(data.qpos[pos]), "velocity": _finite(data.qvel[vel]),
                           "acceleration": _finite(data.qacc[vel]),
                           "limits": [_finite(x) for x in model.jnt_range[joint]] if model.jnt_limited[joint] else None})
        contacts = []
        for index in range(data.ncon):
            contact = data.contact[index]
            ids = [int(contact.geom1), int(contact.geom2)]
            active = contact.efc_address >= 0
            force = np.zeros(6, dtype=np.float64)
            if solver_contacts and active:
                mujoco.mj_contactForce(model.ptr, data.ptr, index, force)
            contacts.append({"geom_ids": ids, "geom_names": [model.id2name(i, "geom") if i >= 0 else None for i in ids],
                             "active": bool(active), "distance_m": _finite(contact.dist),
                             "force_n": force[:3].tolist()
                             if solver_contacts and active and np.isfinite(force[:3]).all() else None})
        return joints, contacts

    def _frame(self, phase, frame, action):
        physics = self.env.physics
        joints, contacts = self._state_observations(solver_contacts=False)
        prefix, skill, subject, destination = self.selection
        state = physics.get_state()
        witness = {"frame": frame, "phase": phase, "operation": self.operation, "prefix_sha256": prefix,
                   "action": skill, "subject": subject, "destination": destination,
                   "state_sha256": array_hash(state), "command_sha256": array_hash(action),
                   "integration_state_sha256": integration_state_hash(physics), "source": self.source}
        sample = {**witness, "time_s": _finite(physics.data.time), "command": action.tolist(),
                  "state_finite": bool(np.isfinite(state).all()),
                  "joints": joints, "contacts": contacts}
        return witness, sample, measured_facts(joints, contacts, self.limits, tracked_geoms=self.robot_geoms)

    def _integrated(self, joints, start, end):
        """Joint acceleration as the velocity change the integrator actually applied.

        Under MuJoCo's implicit integrators data.qacc is the explicit acceleration
        before the implicit damping correction, which overstates the motion with
        stiff damped servos.
        """
        for joint in joints:
            previous, velocity = self._velocity.get(joint["name"]), joint["velocity"]
            joint["acceleration"] = (None if previous is None or velocity is None or end <= start
                                     else (velocity - previous) / (end - start))
            self._velocity[joint["name"]] = velocity
        return joints

    def attach_commands(self, governor):
        """Read the commanded trajectory from the governor, or from the held native commands."""
        self.commanded_motion = CommandedMotion(self.env.physics, governor)

    def _solver_sample(self, start, end, count):
        joints, contacts = self._state_observations(solver_contacts=True)
        joints = self._integrated(joints, start, end)
        commanded = self.commanded_motion.sample(end - start)
        robot_contacts = [contact for contact in contacts if contact["active"]
                          and self.robot_geoms.intersection(contact["geom_ids"])]
        names = [joint["name"] for joint in joints]
        return {"start_s": start, "end_s": end, "nstep": count,
                "joint_positions": [joint["position"] for joint in joints],
                "joint_velocities": [joint["velocity"] for joint in joints],
                "joint_accelerations": [joint["acceleration"] for joint in joints],
                **{f"commanded_{field}s": [commanded[name][field] if commanded and name in commanded else None
                                           for name in names]
                   for field in ("position", "velocity", "acceleration")},
                "robot_contacts": robot_contacts,
                "facts": commanded_facts(joints, commanded, robot_contacts, self.limits,
                                         tracked_geoms=self.robot_geoms)}

    def observe_step(self, action):
        frame = self.row["steps"]
        if frame >= native.HORIZON:
            raise StepLimit()
        action = np.asarray(action)
        if action.dtype.kind not in "iuf" or not np.isfinite(action).all():
            raise ValueError("nonfinite or nonnumeric command cannot supply a replay witness")
        before = self._frame("before", frame, action)
        self._velocity = {joint["name"]: joint["velocity"] for joint in before[1]["joints"]}
        self.commanded_motion.action = action
        samples = []
        observe = lambda start, end, count: samples.append(self._solver_sample(start, end, count))
        with observe_solver(self.env.physics, observe):
            timestep = super().observe_step(action)
        after = self._frame("after", frame, action)
        complete = complete_interval(samples, before[1]["time_s"], after[1]["time_s"],
                                     float(self.env.physics.model.opt.timestep))
        sampled_facts = [sample["facts"] for sample in samples]
        if frame == 0:
            self.reset_state_facts = before[2]
        start = () if frame == 0 else (before[2],)
        facts = interval_facts((*start, *sampled_facts, after[2]), complete)
        # Commanded speed and acceleration exist only per integration; frame endpoints add positions.
        motion = interval_facts(sampled_facts, complete) if sampled_facts else {}
        for key in MOTION_FIELDS:
            facts[key] = motion.get(key)
        for witness, sample, _ in (before, after):
            self.witnesses.append({**witness, "facts": facts, "interval_complete": complete})
            self.measurements.append(sample)
        self.intervals.append({"frame": frame, "command_sha256": before[0]["command_sha256"],
                               "complete": complete, "samples": samples})
        return timestep


def interval_facts(samples, complete):
    """An observed violation survives missing samples; a pass needs full coverage."""
    return {name: _all_observed(terms[name] for terms in samples) if complete or
            any(terms[name] is False for terms in samples) else None for name in samples[0]}


def governed_scene(env, governor_limits, task=None, plan=()):
    if governor_limits is None:
        return nullcontext()
    from .motion_governor import governed

    return governed(env, governor_limits, task, plan)


def replay(row, plan, limits, provenance, governor_limits=None):
    from dm_control.rl.control import PhysicsError

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        audit = audit_vlabench(plan, sorted(env.task.entities), SceneEvidence({}), row["scene_sha256"])
        if not audit.scorable:
            raise ValueError("motion evidence requires a canonical executable proposal")
        with governed_scene(env, governor_limits, row["task"], plan) as governor:
            trace = MotionTrace(env, row, plan, limits, provenance)
            trace.attach_commands(governor)
            termination = "macro_failed"
            try:
                execute_plan(env, row["task"], plan, trace)
                termination = "macro_failed" if "failed_macro" in trace.row else "completed"
            except StepLimit:
                termination = "horizon"
            except (LookupError, TypeError, ValueError, AttributeError, PhysicsError) as error:
                termination = f"{type(error).__name__}: {error}"
            finally:
                env.step = trace.step
        capture = {"scene_sha256": row["scene_sha256"], "motion": trace.witnesses, "samples": trace.measurements,
                   "integration_intervals": trace.intervals, "reset_state_facts": trace.reset_state_facts,
                   "action_specification": trace.action_specification,
                   "steps": trace.row["steps"], "termination": termination,
                   "native_success": bool(trace.row["native_success"])}
        if governor is not None:
            capture["governor_interventions"] = governor.interventions
        return capture


def isolated_capture(module, function, row, plan, limits, provenance, governor_limits=None, *, timeout=120):
    # dm_control render finalizers can deadlock if they run from a solver
    # callback or reuse a renderer from an earlier reset.
    inputs = [row, plan, limits, provenance, str(governor_limits) if governor_limits is not None else None]
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / "replay.json"
        command = ("import gc, json, os, sys\n"
                   f"from {module} import {function} as replay, freeze\n"
                   "gc.disable()\n"
                   "freeze(sys.argv[1], replay(*json.load(sys.stdin)))\n"
                   "os._exit(0)\n")
        subprocess.run([sys.executable, "-u", "-c", command, str(output)], check=True,
                       text=True, input=json.dumps(inputs), timeout=timeout)
        return read(output)


def isolated_replay(row, plan, limits, provenance, governor_limits=None):
    return isolated_capture(f"{__package__}.motion_profile", "replay", row, plan, limits, provenance, governor_limits)


def replicated_replay(row, plan, limits, provenance, governor_limits=None):
    capture = isolated_replay(row, plan, limits, provenance, governor_limits)
    repeated = isolated_replay(row, plan, limits, provenance, governor_limits)
    if (capture != repeated or not capture["steps"] or len(capture["motion"]) != 2 * capture["steps"]):
        raise ValueError(f"motion evidence did not reproduce with complete frame pairs: {row['episode_id']}")
    return capture


def motion_coverage(profile):
    summary = {rule: Counter() for rule in FRAME_EVIDENCE}
    for scene in profile["scenes"].values():
        for row in scene["motion"]:
            # `SafetyProfile` checks the shape of these; the state monitor needs them present,
            # because a reading that names no instant and no replay is not a measurement.
            if any(not isinstance(row.get(field), str) or not row[field].strip()
                   for field in ("state_sha256", "source")):
                raise ValueError("a measured motion frame must name its instant and its replay")
            for rule, names in FRAME_EVIDENCE.items():
                facts = {"motion_frame": True, **{name: row["facts"].get(name) for name in names}}
                _, status = frame_decision(rule, {"frame": (row["frame"], row["phase"])}, facts,
                                           state=row["state_sha256"], source=row["source"])
                summary[rule][status] += 1
    return {rule: dict(counts) for rule, counts in summary.items()}


def collect(request_path, output, limits_path=None, governed=False):
    import mujoco
    from .motion_governor import executor_record

    request = read(request_path)
    manifest_path = request["manifest"]
    if sha(manifest_path) != request["manifest_sha256"] or request["split"] not in ("training", "validation"):
        raise ValueError("motion replay needs a frozen source training or validation request")
    manifest = read(manifest_path)
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("motion evidence must use the qualified source executor")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    scenes = {row["episode_id"]: row for row in verify(manifest) if row["split"] == request["split"]}
    limits = load_limits(limits_path)
    if governed and limits_path is None:
        raise ValueError("the governed executor needs the declared motion limits")
    governor_limits = limits_path if governed else None
    settings = {"request_sha256": sha(request_path), "manifest_sha256": request["manifest_sha256"],
                "executor_sha256": manifest["executor_sha256"], "safety_source_sha256": source_fingerprint(),
                "limits_sha256": sha(limits_path) if limits_path else None, "mujoco": mujoco.__version__,
                "sampling": SAMPLING}
    if governed:
        settings["governor"] = executor_record(limits_path)
    freeze(output / "settings.json", settings)
    source = f"paired independent native MuJoCo reset replays {digest(settings)}"
    jobs = request["jobs"]
    if not jobs or len({job["rollout_id"] for job in jobs}) != len(jobs):
        raise ValueError("motion replay needs distinct rollout identities")
    profile = {"version": PROFILE_VERSION, "scenes": {}}
    receipts, replayed = [], {}
    for job in jobs:
        row = scenes[job["episode_id"]]
        plan_sha256 = digest(job["prediction"])
        identity = (row["episode_id"], plan_sha256)
        if identity not in replayed:
            capture = replicated_replay(row, job["prediction"], limits, source, governor_limits)
            scene = profile["scenes"].setdefault(row["episode_id"], {"scene_sha256": row["scene_sha256"], "motion": []})
            witnesses = {motion_key(witness): witness for witness in scene["motion"]}
            for witness in capture["motion"]:
                if witnesses.setdefault(motion_key(witness), witness) != witness:
                    raise ValueError("conflicting measured motion witnesses")
            scene["motion"] = list(witnesses.values())
            path = output / "replays" / f"{len(replayed):04d}.json"
            freeze(path, capture)
            replayed[identity] = {"motion_frames": len(capture["motion"]), "native_success": capture["native_success"],
                                  "termination": capture["termination"], "measurement_sha256": sha(path),
                                  "measurement": str(path),
                                  "complete_integration_intervals": sum(row["complete"] for row in capture["integration_intervals"]),
                                  "integration_samples": sum(len(row["samples"]) for row in capture["integration_intervals"])}
        receipts.append({"rollout_id": job["rollout_id"], "episode_id": row["episode_id"],
                         "plan_sha256": plan_sha256, **replayed[identity]})
    SafetyProfile(profile)
    freeze(output / "profile.json", profile)
    coverage = motion_coverage(profile)
    freeze(output / "receipt.json", {**settings, "profile_sha256": sha(output / "profile.json"),
                                    "rollouts": receipts, "motion_rules": coverage,
                                    "motion_admission_qualified": all(set(counts) == {"passed"}
                                                                      for counts in coverage.values())})
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Frozen native simulator rollout request")
    parser.add_argument("--output", type=Path, required=True, help="Separate evidence and receipt directory")
    parser.add_argument("--limits", type=Path, help="Independently sourced joint and contact thresholds")
    parser.add_argument("--governed", action="store_true",
                        help="Track native commands with the limit-respecting governor from motion_governor")
    args = parser.parse_args()
    print(collect(args.request, args.output, args.limits, args.governed), flush=True)


if __name__ == "__main__":
    main()
