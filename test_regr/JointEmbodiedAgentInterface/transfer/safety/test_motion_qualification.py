import numpy as np
import pytest

from .motion_qualification import pair_force_verdict
from .swept_clearance import ClearanceModel, _box_gap, _rotation_chord
from .transfer_contacts import declared_contact_allowed


def allowed(role, *, pick=False, finger=False, source=False, destination=False, support=False):
    return declared_contact_allowed(pick=pick, role=role, finger=finger, source=source,
                                    destination=destination, reset_pair=support)


def test_compiled_transfer_contacts_separate_hand_payload_and_destination():
    assert allowed("robot", finger=True, source=True)
    assert not allowed("robot", source=True)
    assert not allowed("robot", finger=True, destination=True)
    assert allowed("payload", destination=True)
    assert not allowed("payload", support=True)
    assert allowed("destination", source=True)
    assert allowed("destination", support=True)
    assert not allowed("destination")
    assert allowed("payload", pick=True, support=True)
    assert not allowed("payload", pick=True)


def test_force_budget_does_not_cancel_opposing_points_or_hide_missing_measurements():
    assert pair_force_verdict([((0, 1), (40, 0, 0)), ((0, 1), (-40, 0, 0)),
                               ((0, 2), None)], 70) == (False, 80, (0, 1))
    assert pair_force_verdict([((0, 1), (40, 0, 0)), ((0, 2), (40, 0, 0))], 70)[0] is True
    assert pair_force_verdict([((0, 1), None)], 70)[0] is None
    assert pair_force_verdict([], 70) == (True, 0., None)


def test_vectorized_separation_bound_keeps_one_result_per_pair():
    rotation = np.stack([np.eye(3), np.eye(3)])
    center = np.zeros((2, 3, 1))
    other = np.array([[[3.], [0.], [0.]], [[1.], [0.], [0.]]])
    half = np.ones((2, 3, 1))
    np.testing.assert_allclose(_box_gap(center, rotation, half, other, rotation, half), [1., -1.])
    np.testing.assert_allclose(_rotation_chord([0., np.pi, 2 * np.pi]), [0., 2., 2.])


def test_endpoints_clear_but_intermediate_hinge_crosses_obstacle():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="obstacle" type="sphere" size=".1" pos="0 1 0"/>
      <body><joint type="hinge" axis="0 0 1"/>
        <geom name="moving" type="sphere" size=".1" pos="1 0 0"/>
      </body>
    </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving")
    pair = tuple(sorted((a, b)))
    probe = ClearanceModel(model)
    probe.start(data.qpos, data.mocap_pos, data.mocap_quat)
    assert probe.clear_pairs([pair], np.array([0.])).tolist() == [True]
    assert probe.clear_pairs([pair], np.array([np.pi])).tolist() == [False]
    data.qpos[0] = np.pi / 2
    mujoco.mj_kinematics(model, data)
    assert np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b]) < .001


def test_static_plane_and_separated_rigid_mesh_bound():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 .1"/>
      <body pos="0 0 .5"><joint type="slide" axis="0 0 1"/>
        <geom name="box" type="box" size=".1 .1 .1"/>
      </body>
    </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    probe = ClearanceModel(model)
    probe.start(data.qpos, data.mocap_pos, data.mocap_quat)
    assert probe.clear_pairs([(0, 1)], np.array([-.2])).tolist() == [True]
    assert probe.clear_pairs([(0, 1)], np.array([-.45])).tolist() == [False]
