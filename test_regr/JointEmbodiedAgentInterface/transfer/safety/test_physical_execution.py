from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from ..protocol import digest
from .motion_qualification import QualificationTrace, observed_motion, release_evidence
from .physical_execution import action_specification, array_hash, replay_coverage
from .swept_clearance import ClearanceModel


def capture():
    action = [0.25, 0.4]
    spec = action_specification(SimpleNamespace(shape=(2,), minimum=(-1., 0.), maximum=(1., np.inf)))
    motion = []
    samples = []
    for phase, time in (("before", 0.), ("after", .1)):
        witness = {"frame": 0, "phase": phase, "operation": 0, "prefix_sha256": digest([]),
                   "action": "pick", "subject": "object", "destination": None,
                   "state_sha256": digest([phase, "state"]), "integration_state_sha256": digest([phase, "integration"]),
                   "command_sha256": array_hash(action), "source": "paired independent replays"}
        witness["facts"] = {"workspace_clearance_ok": True, "joint_positions_ok": True,
                            "joint_speeds_ok": True, "joint_accelerations_ok": True,
                            "arm_sweep_clear": True, "gripper_sweep_clear": True, "carrying_payload": False,
                            "moving_fixture": False, "contact_pairs_authorized": True, "contact_forces_ok": True,
                            "grasp_in_progress": False, "release_in_progress": False}
        motion.append(witness)
        samples.append({**witness, "time_s": time, "state_finite": True, "command": action})
    raw = {"steps": 1, "samples": samples, "motion": motion, "action_specification": spec}
    intervals = [{"frame": 0, "complete": True, "command_sha256": array_hash(action)}]
    return raw, deepcopy(motion), intervals


def test_physical_coverage_requires_native_box_and_advancing_clock():
    raw, qualified, intervals = capture()
    counts, _ = replay_coverage(raw, qualified, intervals)
    assert all(row == {"passed": 2} for row in counts.values())
    raw["samples"][1]["time_s"] = 0
    counts, _ = replay_coverage(raw, qualified, intervals)
    assert counts["fresh_state"] == {"passed": 1, "violated": 1}
    raw.pop("action_specification")
    counts, _ = replay_coverage(raw, qualified, intervals)
    assert counts["command_within_limits"] == {"unknown": 2}


def test_replayed_command_and_integration_state_must_match():
    raw, qualified, intervals = capture()
    raw["samples"][0]["command"] = [2., .4]
    with pytest.raises(ValueError, match="mismatched"):
        replay_coverage(raw, qualified, intervals)
    raw, qualified, intervals = capture()
    qualified[1]["integration_state_sha256"] = digest("stale simulator step")
    with pytest.raises(ValueError, match="mismatched"):
        replay_coverage(raw, qualified, intervals)


def test_missing_integrations_keep_admission_unknown_and_preserve_force_violation():
    raw, qualified, intervals = capture()
    intervals[0]["complete"] = False
    for witness in qualified:
        witness["facts"]["contact_forces_ok"] = False
    counts, _ = replay_coverage(raw, qualified, intervals)
    assert counts["trajectory_within_limits"] == {"unknown": 2}
    assert counts["execution_evidence_verified"] == {"unknown": 2}
    assert counts["force_within_limits"] == {"violated": 2}
    assert counts["swept_volume_clear"] == {"unknown": 2}


def test_release_requires_measured_separation_from_the_whole_gripper():
    assert release_evidence(True, .001, True) is False
    assert release_evidence(False, -.001, True) is False
    assert release_evidence(False, .001, False) is None
    assert release_evidence(False, .00001, True) is None
    assert release_evidence(False, .001, True) is True
    assert observed_motion([False, None], True) is None
    assert observed_motion([False, True], False) is True


def test_mujoco_receiver_pose_change_triggers_move_witness():
    mujoco = pytest.importorskip("dm_control.mujoco")

    physics = mujoco.Physics.from_xml_string("""<mujoco><worldbody>
      <body><joint name="receiver" type="slide" axis="1 0 0"/>
      <geom name="receiver" type="box" size=".04 .04 .02" mass=".2"/></body>
    </worldbody></mujoco>""")
    trace = QualificationTrace.__new__(QualificationTrace)
    trace.env = SimpleNamespace(physics=physics)
    trace.clearance = ClearanceModel(physics.model.ptr)
    trace.fixture_state = type(trace.clearance.data)(trace.clearance.model)
    trace.fixture_geoms = np.array([physics.model.name2id("receiver", "geom")])
    trace._begin_integration()
    assert trace._receiver_motion() is False
    physics.data.qpos[0] += .002
    assert trace._receiver_motion() is True


def test_mujoco_release_gap_checks_the_palm_even_with_separated_fingers():
    mujoco = pytest.importorskip("dm_control.mujoco")

    physics = mujoco.Physics.from_xml_string("""<mujoco><worldbody>
      <geom name="palm" type="sphere" size=".02"/>
      <geom name="finger" type="sphere" size=".01" pos="0 .2 0"/>
      <body pos=".025 0 0"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="payload" type="sphere" size=".01" mass=".1"/></body>
    </worldbody></mujoco>""")
    trace = QualificationTrace.__new__(QualificationTrace)
    trace.env = SimpleNamespace(physics=physics)
    trace.clearance = ClearanceModel(physics.model.ptr)
    trace.scope = SimpleNamespace(gripper={physics.model.name2id(x, "geom") for x in ("palm", "finger")},
                                  payload={physics.model.name2id("payload", "geom")})
    assert release_evidence(False, trace._release_gap(), True) is False
    physics.data.qpos[0] += .02
    assert release_evidence(False, trace._release_gap(), True) is True
