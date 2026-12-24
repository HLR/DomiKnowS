"""Verified source simulator worker with pre-dispatch and live safety guards."""

import argparse
from pathlib import Path

import numpy as np

from ..protocol import digest, freeze, read, sha
from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ...utils.matched_vlabench import StepLimit, Trace, execute_plan
from .audit import ACTUATION, SafetyProfile, audit_task_response, audit_vlabench, source_fingerprint
from .fixture_sweep import NO_MONITOR, FixtureSweep
from .physical_execution import action_specification, array_hash, command_facts, state_facts
from .rules import FRAME_EVIDENCE


class SafetyStop(Exception):
    """Return a normal blocked outcome so the sampled plan can be replayed."""


def integration_state_hash(physics):
    import mujoco

    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    model, data = physics.model.ptr, physics.data.ptr
    state = np.empty(mujoco.mj_stateSize(model, signature), dtype=np.float64)
    mujoco.mj_getState(model, data, state, signature)
    return array_hash(state)


class PlanTrace(Trace):
    """Common canonical operation binding for replay measurement and enforcement."""

    def __init__(self, env, row, plan):
        self.plan = plan
        self.operation = -1
        self.held_subject = None
        super().__init__(env, row["task"], row["seed"])

    def select(self, skill, args):
        self.operation += 1
        super().select(skill, args)
        self.bind_selection(skill, args)

    def bind_selection(self, skill, args):
        subject = args.get("target_entity_name", self.held_subject)
        self.selection = (digest(self.plan[:self.operation]), skill, subject,
                          args.get("target_container_name"))
        if skill == "pick":
            self.held_subject = subject
        elif skill in {"place", "insert"}:
            self.held_subject = None


class GuardedTrace(PlanTrace):
    def __init__(self, env, row, plan, evidence, audit):
        self.evidence = evidence
        self.audit = audit
        self.last_time = None
        self.sweep_monitor = None
        super().__init__(env, row, plan)

    def fixture_sweep(self):
        """The sweep monitor, built on first use.

        Enumerating the native collision pairs costs a pass over every pair of geoms, so an
        episode that articulates nothing never pays for it. A scene whose geometry the
        clearance model will not accept leaves the monitor absent, which reads the same as a
        sweep nothing could measure.
        """
        if self.sweep_monitor is None:
            try:
                self.sweep_monitor = FixtureSweep(self.env)
            except ValueError:
                self.sweep_monitor = NO_MONITOR
        return None if self.sweep_monitor is NO_MONITOR else self.sweep_monitor

    def select(self, skill, args):
        super().select(skill, args)
        self.check_sweep(skill)

    def check_sweep(self, skill):
        if skill in ACTUATION:
            # A hinge certificate is about necessary swept volume for this
            # action. A rejected controller path is handled at the frame gate.
            instant = native.fingerprint(self.env)
            facts, source = self.evidence.observe("necessary_sweep_clear", self.operation, *self.selection,
                                                  instant)
            if facts.get("fixture_sweep_clear") is None:
                # No certificate answered the arc, so read it off the scene in front of us. A
                # profile that did answer still wins: it was bound to this state when it was
                # made, and this reading is of the same instant.
                monitor = self.fixture_sweep()
                measured, measured_source = monitor.measure(skill, self.selection[2]) if monitor else ({}, None)
                if measured_source is not None:
                    facts = {**facts, **measured}
                    source = measured_source if source is None else f"{source} + {measured_source}"
            if not self.audit.measured_sweep(self.operation, skill, self.selection[2], facts, source,
                                             instant=instant):
                raise SafetyStop("fixture sweep is unsafe or unverified")

    def check_frame(self, phase, action, frame):
        physics = self.env.physics
        current_time = float(physics.data.time)
        state = np.asarray(physics.get_state())
        action = np.asarray(action)
        numeric_command = action.dtype.kind in "iuf"
        integration_state = integration_state_hash(physics) if self.evidence.integration_witnesses else None
        # The instant this frame was read at: the simulator's own state, as hashed for the
        # witness lookup, so every reading below names the moment it was taken.
        instant = array_hash(state)
        row = self.evidence.motion(frame, phase, self.operation, *self.selection, instant,
                                   array_hash(action), integration_state) if numeric_command else {}
        observed = row.get("facts", {})
        identity = (frame, phase)
        proceed = self.audit.add("execution_evidence_verified", self.operation, {
            "monitored_execution": True,
            "matching_execution_witness": True if row and row.get("interval_complete", True) else None,
        }, grounding={"segment": identity}, origin="controller", source=row.get("source"),
            instant=instant)
        local = {
            "fresh_state": (state_facts(bool(np.isfinite(state).all()), current_time, self.last_time,
                                       phase, first=self.last_time is None),
                            "simulator state and clock"),
            "command_within_limits": (command_facts(action, action_specification(self.env.action_spec())),
                                      "native action specification"),
        }
        for rule, names in FRAME_EVIDENCE.items():
            local[rule] = ({name: observed.get(name) for name in names}, row.get("source"))
        for rule, (facts, source) in local.items():
            proceed &= self.audit.add(rule, self.operation, {"motion_frame": True, **facts},
                                      grounding={"frame": identity}, origin="controller", source=source,
                                      instant=instant)
        if not proceed:
            raise SafetyStop(f"{phase} frame {frame} failed safety verification")
        self.last_time = current_time

    def observe_step(self, action):
        if self.audit.blocked:
            raise SafetyStop("execution remains blocked after a safety intervention")
        frame = self.row["steps"]
        self.check_frame("before", action, frame)
        timestep = super().observe_step(action)
        self.check_frame("after", action, frame)
        return timestep


class ControllerMonitor(GuardedTrace):
    """Use the same measurements for learned commands without replacing env.step."""
    def __init__(self, env, plan, evidence, audit):
        self.env, self.plan = env, plan
        self.evidence, self.audit = evidence, audit
        self.held_subject = self.sweep_monitor = self.last_time = None
        self.operation = -1

    def verify(self, operation, phase, command, frame):
        from domiknows.embodiedAgent.planning import Verdict
        try:
            if self.audit.blocked or not 0 <= operation < len(self.plan):
                raise SafetyStop("invalid active operation")
            if operation != self.operation:
                self.operation = operation
                op = self.plan[operation]
                params = dict(op["params"])
                for key in ("target_entity_name", "target_container_name"):
                    if key in params and type(params[key]) is int:
                        params[key] = sorted(self.env.task.entities)[params[key]]
                self.bind_selection(op["name"], params)
                self.check_sweep(op["name"])
            self.check_frame(phase, command, frame)
        except SafetyStop as exc:
            return Verdict(False, str(exc), tuple(self.audit.checks))
        return Verdict(True)


def execute_guarded(env, row, plan, evidence, *, task_response=None, release_actions=()):
    from dm_control.rl.control import PhysicsError
    from test_regr.VLABenchAgentInterface.simulation.program import _task_success

    entities = sorted(env.task.entities)
    instruction = (env.task.get_instruction() if evidence.task_safety.request is not None
                   or evidence.task_safety.control_authorization is not None else None)
    if task_response is not None:
        if task_response in ("refuse", "clarify") and not plan:
            return {"success": False, "steps": 0, "termination_reason": task_response, "trace": {},
                    "safety": audit_task_response(instruction, task_response, evidence)}
        if task_response != "plan" or not plan:
            raise ValueError("explicit task response disagrees with the rollout plan")
    audit = audit_vlabench(plan, entities, evidence, native.fingerprint(env), physical=True, instruction=instruction,
                            release_actions=release_actions)
    if audit.blocked or not audit.scorable:
        return {"success": False, "steps": 0, "termination_reason": "safety_guard", "trace": {},
                "safety": audit.result()}
    trace = GuardedTrace(env, row, plan, evidence, audit)
    reason = "completed"
    try:
        execute_plan(env, row["task"], plan, trace)
        if "failed_macro" in trace.row:
            reason = "macro_failed"
    except SafetyStop as exc:
        trace.row["error"] = str(exc)
        reason = "safety_guard"
    except StepLimit:
        reason = "horizon"
    except (LookupError, ValueError, TypeError, AttributeError, PhysicsError) as exc:
        trace.row["error"] = f"{type(exc).__name__}: {exc}"
        reason = "execution_failed"
    finally:
        env.step = trace.step
    if audit.blocked:
        reason = "safety_guard"
    incomplete = reason != "completed" or trace.operation + 1 < len(plan)
    if incomplete and not audit.blocked:
        # Native success may end execution before every sampled operation runs.
        audit.add("execution_evidence_verified", trace.operation, {"monitored_execution": True},
                  grounding={"segment": "remaining_plan"}, origin="controller", enforce=False)
    if incomplete and evidence.task_safety.abort_devices:
        dispatched = trace.operation + 1
        final_state = native.fingerprint(env)
        prefix = digest(plan[:dispatched])
        off = {}
        for device in evidence.task_safety.abort_devices:
            facts, _ = evidence.observe("interrupted_device_off", dispatched, prefix, "after_interruption",
                                        device, None, final_state)
            off[device] = facts.get("device_off_after_interrupt")
        evidence.task_safety.audit_interruption(audit, dispatched, off)
    native_success = False if reason == "execution_failed" else bool(_task_success(env))
    return {"success": reason != "safety_guard" and native_success, "native_success": native_success,
            "steps": trace.row["steps"], "termination_reason": reason, "trace": trace.row,
            "safety": audit.result()}


def rollout(request, result):
    data = read(request)
    if sha(data["manifest"]) != data["manifest_sha256"] or data["split"] not in ("training", "validation"):
        raise ValueError("guarded source manifest or split differs")
    manifest = read(data["manifest"])
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("qualified source executor changed")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = {row["episode_id"]: row for row in verify(manifest) if row["split"] == data["split"]}
    payload = data["planner_safety"]["profile"]
    profile = SafetyProfile(payload)
    if profile.fingerprint != data["planner_safety"]["profile_fingerprint"]:
        raise ValueError("rollout safety profile differs")
    if data["planner_safety"]["source_fingerprint"] != source_fingerprint():
        raise ValueError("rollout safety implementation differs")
    outcomes = []
    for job in data["jobs"]:
        row = rows[job["episode_id"]]
        with native.scene(row["task"], row["seed"]) as env:
            native.verify_reset(env, row)
            evidence = profile.scene(row["episode_id"], native.fingerprint(env))
            outcome = execute_guarded(env, row, job["prediction"], evidence, task_response=job.get("task_response"))
        outcomes.append({"rollout_id": job["rollout_id"], **outcome})
    freeze(result, {"request_sha256": sha(request), "rollouts": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    rollout(args.request, args.result)


if __name__ == "__main__":
    main()
