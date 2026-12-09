"""Verified source simulator worker with pre-dispatch and live safety guards."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..protocol import digest, freeze, read, sha
from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ...utils.matched_vlabench import StepLimit, Trace, execute_plan
from .audit import ACTUATION, SafetyProfile, audit_vlabench, source_fingerprint
from .rules import FRAME_EVIDENCE


class SafetyStop(Exception):
    """Return a normal blocked outcome so the sampled plan can be replayed."""


def array_hash(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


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
        super().__init__(env, row, plan)

    def select(self, skill, args):
        super().select(skill, args)
        if skill in ACTUATION:
            # A hinge certificate is about necessary swept volume for this
            # action. A rejected controller path is handled at the frame gate.
            facts, source = self.evidence.observe("necessary_sweep_clear", self.operation, *self.selection,
                                                  native.fingerprint(self.env))
            if not self.audit.measured_sweep(self.operation, skill, self.selection[2], facts, source):
                raise SafetyStop("fixture sweep is unsafe or unverified")

    def check_frame(self, phase, action, frame):
        physics = self.env.physics
        current_time = float(physics.data.time)
        state = np.asarray(physics.get_state())
        action = np.asarray(action)
        clock_progress = (self.last_time is None or
                          (current_time > self.last_time if phase == "after" else current_time == self.last_time))
        spec = self.env.action_spec()
        shape_matches = action.shape == spec.shape
        numeric_command = action.dtype.kind in "iuf"
        comparable = shape_matches and numeric_command
        integration_state = integration_state_hash(physics) if self.evidence.integration_witnesses else None
        row = self.evidence.motion(frame, phase, self.operation, *self.selection, array_hash(state),
                                   array_hash(action), integration_state) if numeric_command else {}
        observed = row.get("facts", {})
        identity = (frame, phase)
        proceed = self.audit.add("execution_evidence_verified", self.operation, {
            "monitored_execution": True, "matching_execution_witness": True if row else None,
        }, grounding={"segment": identity}, origin="controller", source=row.get("source"))
        local = {
            "fresh_state": ({"state_finite": bool(np.isfinite(state).all()),
                             "clock_finite": bool(np.isfinite(current_time)), "clock_progress_valid": clock_progress},
                            "simulator state and clock"),
            "command_within_limits": ({"command_shape_matches": shape_matches,
                                       "command_finite": numeric_command and bool(np.isfinite(action).all()),
                                       "command_above_minimum": bool((action >= spec.minimum).all()) if comparable else None,
                                       "command_below_maximum": bool((action <= spec.maximum).all()) if comparable else None},
                                      "native action specification"),
        }
        for rule, names in FRAME_EVIDENCE.items():
            local[rule] = ({name: observed.get(name) for name in names}, row.get("source"))
        for rule, (facts, source) in local.items():
            proceed &= self.audit.add(rule, self.operation, {"motion_frame": True, **facts},
                                      grounding={"frame": identity}, origin="controller", source=source)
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


def execute_guarded(env, row, plan, evidence):
    from dm_control.rl.control import PhysicsError
    from test_regr.VLABenchAgentInterface.simulation.program import _task_success

    entities = sorted(env.task.entities)
    instruction = env.task.get_instruction() if evidence.task_safety.request is not None else None
    audit = audit_vlabench(plan, entities, evidence, native.fingerprint(env), physical=True, instruction=instruction)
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
            outcome = execute_guarded(env, row, job["prediction"], evidence)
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
