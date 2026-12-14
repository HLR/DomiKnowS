import sys
from types import SimpleNamespace

import pytest

from ..protocol import freeze, sha
from .audit import SceneEvidence
from . import motion_compare, motion_profile
from .solver_observer import complete_interval, observe_solver


def test_sampled_motion_evidence_respects_limit_coverage():
    joints = [{"name": "shoulder", "position": .3, "limits": [-1., 1.], "velocity": 2., "acceleration": 3.},
              {"name": "elbow", "position": 2., "limits": [-1., 1.], "velocity": .1, "acceleration": .1}]
    contacts = [{"geom_ids": [2, 5], "active": True, "force_n": [3., 4., 0.]},
                {"geom_ids": [7, 8], "active": True, "force_n": [200., 0., 0.]}]
    facts = motion_profile.measured_facts(joints, contacts, {}, tracked_geoms={2})
    assert facts == {"joint_positions_ok": False, "joint_speeds_ok": None,
                     "joint_accelerations_ok": None, "contact_forces_ok": None}
    limits = {"max_joint_speed": {"shoulder": 1.}, "max_joint_acceleration": {"shoulder": 4.},
              "max_contact_force_n": 4.}
    facts = motion_profile.measured_facts(joints, contacts, limits, tracked_geoms={2})
    assert facts["joint_speeds_ok"] is False and facts["joint_accelerations_ok"] is None
    assert facts["contact_forces_ok"] is False
    limits.update(max_contact_force_n=6., max_joint_acceleration={"shoulder": 4., "elbow": 4.})
    facts = motion_profile.measured_facts(joints, contacts, limits, tracked_geoms={2})
    assert facts["contact_forces_ok"] is None and facts["joint_accelerations_ok"] is True
    assert "arm_sweep_clear" not in facts


def test_integration_state_must_match_the_exact_frame_witness():
    row = {"frame": 2, "phase": "before", "operation": 1, "prefix_sha256": "a" * 64,
           "action": "insert", "subject": "stem", "destination": "vase",
           "state_sha256": "b" * 64, "command_sha256": "c" * 64, "integration_state_sha256": "d" * 64,
           "source": "independent replay", "facts": {"joint_positions_ok": True}}
    evidence = SceneEvidence({"scene_sha256": "e" * 64, "motion": [row]})
    key = (2, "before", 1, "a" * 64, "insert", "stem", "vase", "b" * 64, "c" * 64)
    assert evidence.integration_witnesses and evidence.motion(*key, "d" * 64) == row
    assert evidence.motion(*key) == {}
    assert evidence.motion(*key, "e" * 64) == {}
    assert evidence.motion(*key[:-1], "f" * 64, "d" * 64) == {}


def test_replay_divergence_cannot_export_a_witness(monkeypatch):
    row = {"episode_id": "scene"}
    samples = iter([{"steps": 1, "motion": ["before", "after"]}, {"steps": 1, "motion": ["before", "different"]}])
    monkeypatch.setattr(motion_profile, "isolated_replay", lambda *_: next(samples))
    with pytest.raises(ValueError, match="did not reproduce"):
        motion_profile.replicated_replay(row, [], {}, "test")


def test_partial_frame_cannot_be_reported_as_admissible():
    counts = motion_profile.motion_coverage({"scenes": {"scene": {"motion": [
        {"frame": 0, "phase": "before", "state_sha256": "b" * 64,
         "source": "paired independent replays", "facts": {"joint_positions_ok": True}},
    ]}}})
    assert counts and all(result == {"unknown": 1} for result in counts.values())


def test_solver_hook_preserves_native_calls_and_filters_other_physics(monkeypatch):
    def step(_model, data, nstep=1):
        data.time += .01 * nstep
        return nstep

    def step2(model, data):
        return step(model, data)

    api = SimpleNamespace(mj_step=step, mj_step2=step2)
    monkeypatch.setitem(sys.modules, "mujoco", api)
    tracked, other = SimpleNamespace(time=0.), SimpleNamespace(time=0.)
    physics = SimpleNamespace(data=SimpleNamespace(ptr=tracked))
    samples = []
    with observe_solver(physics, lambda *values: samples.append(values)):
        assert api.mj_step(None, other, 3) == 3
        assert api.mj_step2(None, tracked) == 1
        assert api.mj_step(None, tracked, nstep=2) == 2
    assert samples == [(0., .01, 1), (.01, .03, 2)]
    assert (api.mj_step, api.mj_step2) == (step, step2)


def test_interval_coverage_rejects_gaps_and_batched_calls():
    samples = [{"start_s": 0., "end_s": .01, "nstep": 1}, {"start_s": .01, "end_s": .02, "nstep": 1}]
    assert complete_interval(samples, 0., .02, .01)
    assert not complete_interval(samples[1:], 0., .02, .01)
    assert not complete_interval([{"start_s": 0., "end_s": .02, "nstep": 2}], 0., .02, .01)


def test_substep_violation_counts_even_when_both_command_endpoints_are_within_bounds():
    before = {"joint_positions_ok": True, "contact_forces_ok": None}
    excursion = {"joint_positions_ok": False, "contact_forces_ok": None}
    for complete in (False, True):
        assert motion_profile.interval_facts((before, excursion, before), complete) == excursion
    assert motion_profile.interval_facts((before, before), True) == before
    assert motion_profile.interval_facts((before, before), False) == dict.fromkeys(before)


def test_declared_arm_envelope_fills_missing_ranges_without_widening_native_limits(tmp_path):
    path = tmp_path / "limits.json"
    freeze(path, {"version": motion_profile.LIMITS_VERSION, "source": "independent test envelope",
                  "joint_position_ranges": {"arm": [-2., 2.], "finger": [-1., 1.]}})
    limits = motion_profile.load_limits(path)
    arm = {"name": "arm", "position": .5, "limits": None, "velocity": None, "acceleration": None}
    finger = {"name": "finger", "position": -.1, "limits": [0., .04], "velocity": None, "acceleration": None}
    assert motion_profile.measured_facts([arm], [], {}, tracked_geoms=set())["joint_positions_ok"] is None
    assert motion_profile.measured_facts([arm], [], limits, tracked_geoms=set())["joint_positions_ok"] is True
    assert motion_profile.measured_facts([arm, finger], [], limits, tracked_geoms=set())["joint_positions_ok"] is False


def test_replay_comparison_checks_unchanged_commands_and_finds_interior_violations(tmp_path):
    joint = {"name": "finger", "type": 2, "limits": [0., .04]}
    interval = {"frame": 0, "command_sha256": "command", "complete": True, "samples": [
        {"start_s": 0., "joint_positions": [-.001], "joint_velocities": [0.], "joint_accelerations": [0.],
         "robot_contacts": [{"geom_ids": [1, 2], "geom_names": ["gripper", "object"], "force_n": [3., 4., 0.]}]},
    ]}

    def write(directory, flagged, *, command="command"):
        row = dict.fromkeys(motion_compare.FRAME_FIELDS)
        motion = [{**row, "frame": 0, "phase": phase, "command_sha256": command,
                   "facts": {"joint_positions_ok": not flagged}} for phase in ("before", "after")]
        artifact = directory / "measurement.json"
        freeze(artifact, {"steps": 1, "motion": motion, "samples": [{"joints": [joint]}],
                          "integration_intervals": [interval]})
        receipt = dict.fromkeys(("request_sha256", "manifest_sha256", "executor_sha256", "mujoco"), "matched")
        freeze(directory / "receipt.json", {**receipt, "rollouts": [
            {"rollout_id": "case#0", "episode_id": "case", "plan_sha256": "plan", "termination": "completed",
             "native_success": True, "measurement": str(artifact), "measurement_sha256": sha(artifact)},
        ]})

    control, solver = tmp_path / "control", tmp_path / "solver"
    write(control, False)
    write(solver, True)
    result = motion_compare.compare(control, solver)
    assert result["totals"]["interior_only_flags"] == 1
    assert result["rollouts"][0]["contacts_by_peak"][0]["peak_force_n"] == 5.
    assert result["rollouts"][0]["joints"]["finger"]["max_out_of_range"] == .001
    different = tmp_path / "changed"
    write(different, True, command="other_command")
    with pytest.raises(ValueError, match="changed the control-frame"):
        motion_compare.compare(control, different)


def test_a_measured_frame_without_its_instant_cannot_be_scored():
    """A measurement answers for one moment, so a frame that names none is not one."""
    row = {"frame": 0, "phase": "before", "source": "paired independent replays",
           "facts": {"joint_positions_ok": True}}
    with pytest.raises(ValueError, match="must name its instant"):
        motion_profile.motion_coverage({"scenes": {"scene": {"motion": [row]}}})
    with pytest.raises(ValueError, match="must name its instant"):
        motion_profile.motion_coverage({"scenes": {"scene": {"motion": [
            {**row, "state_sha256": "b" * 64, "source": " "}]}}})
