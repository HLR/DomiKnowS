import numpy as np
import pytest

from .motion_qualification import pair_force_verdict
from .swept_clearance import ClearanceModel, _box_gap, _rotation_chord
from .transfer_contacts import declared_contact_allowed


def allowed(role, *, pick=False, finger=False, gripper=False, source=False, destination=False, support=False):
    return declared_contact_allowed(pick=pick, role=role, finger=finger, gripper=gripper, source=source,
                                    destination=destination, reset_pair=support)


def test_compiled_transfer_contacts_separate_hand_payload_and_destination():
    assert allowed("robot", finger=True, source=True)
    assert not allowed("robot", source=True)
    assert not allowed("robot", finger=True, destination=True)
    # The palm may touch the carried payload, but not the receiver, and not during the pick itself.
    assert allowed("robot", gripper=True, source=True)
    assert not allowed("robot", gripper=True, destination=True)
    assert not allowed("robot", pick=True, gripper=True, source=True)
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


def test_governed_setpoint_respects_speed_and_acceleration_budgets_and_stops():
    from .motion_governor import advance_setpoint

    vmax, amax, dt = np.array([1., .5]), np.array([3., 2.]), 1e-3
    position, velocity, target = np.zeros(2), np.zeros(2), np.array([1.2, -.3])
    # Judge the positions the controller receives, including the final landing on the target.
    positions = [position]
    for step in range(4000):
        position, velocity = advance_setpoint(position, velocity, target, vmax, amax, dt)
        positions.append(position)
    speeds = np.diff(positions, axis=0) / dt
    assert (np.abs(speeds) <= vmax + 1e-9).all()
    assert (np.abs(np.diff(speeds, axis=0)) <= amax * dt * (1 + 1e-6)).all()
    np.testing.assert_array_equal(position, target)
    np.testing.assert_allclose(velocity, 0.)


def test_grip_needs_an_active_payload_contact_on_every_finger_side():
    from .motion_governor import grips

    payload, sides = {10, 11}, ({1}, {2})
    assert grips([(1, 10), (11, 2), (20, 11)], payload, sides)
    assert not grips([(1, 10), (20, 11)], payload, sides)
    # A finger touching the other finger or the scene is not a grip.
    assert not grips([(1, 10), (1, 2), (2, 20)], payload, sides)
    assert not grips([], payload, sides)


def test_extraction_lasts_while_the_held_payload_is_nested_in_its_support_without_contact():
    mujoco = pytest.importorskip("mujoco")
    from types import SimpleNamespace
    from .motion_governor import SUPPORT_GAP_M, Governor

    # A tube floats in a ring of four walls with 0.5 mm play (no contact, as with gravity off); a cup stands apart.
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 .1"/>
      <geom type="box" size=".03 .005 .02" pos="0 .0155 .02"/><geom type="box" size=".03 .005 .02" pos="0 -.0155 .02"/>
      <geom type="box" size=".005 .03 .02" pos=".0155 0 .02"/><geom type="box" size=".005 .03 .02" pos="-.0155 0 .02"/>
      <geom name="cup" type="cylinder" size=".02 .03" pos=".3 0 .03"/>
      <body name="tube" pos="0 0 .06"><freejoint/><geom name="tube" type="cylinder" size=".01 .05"/></body>
      <geom name="finger1" type="box" size=".005 .005 .005" pos="0 .1 .5"/>
      <geom name="finger2" type="box" size=".005 .005 .005" pos="0 -.1 .5"/>
    </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    tube, cup = model.geom("tube").id, model.geom("cup").id
    first, second = model.geom("finger1").id, model.geom("finger2").id
    held = SimpleNamespace(geom1=np.array([first, tube]), geom2=np.array([tube, second]), efc_address=np.array([0, 1]))
    physics = SimpleNamespace(model=SimpleNamespace(ptr=model), data=SimpleNamespace(ptr=SimpleNamespace(
        contact=held, geom_xpos=data.geom_xpos, geom_xmat=data.geom_xmat)))
    governor = Governor.__new__(Governor)
    governor.env = SimpleNamespace(physics=physics)
    governor.finger_sides = (frozenset({first}), frozenset({second}))
    governor.scene_geoms = [g for g in range(model.ngeom) if g not in (first, second)]
    governor.boxed = frozenset(range(1, model.ngeom))
    governor.hold([tube])
    # The walls hold the tube; the floor plane has no box and the cup stands far away.
    assert governor.support_geoms == {1, 2, 3, 4} and cup not in governor.support_geoms
    assert governor._extracting(physics)
    held.geom2 = np.array([tube, 3])
    assert not governor._extracting(physics)
    held.geom2 = np.array([tube, second])
    data.qpos[2] += .06 + 2 * SUPPORT_GAP_M
    mujoco.mj_forward(model, data)
    assert not governor._extracting(physics)


def test_revolute_wrap_keeps_pose_and_prefers_the_nearest_admissible_angle():
    from .motion_governor import wrap_revolute

    low, high = np.array([-2.8, -.0]), np.array([2.8, 3.7])
    wrapped = wrap_revolute([-5.88, 4.91], [0., 1.5], low, high)
    np.testing.assert_allclose(wrapped, [-5.88 + 2 * np.pi, 4.91])


class _Setpoint:
    def __init__(self, values):
        self.values = values

    def commanded(self):
        return self.values


def test_commanded_motion_differentiates_what_the_controller_receives():
    from types import SimpleNamespace
    from .motion_profile import COMMAND_JOINTS, CommandedMotion, commanded_facts

    start = np.zeros(len(COMMAND_JOINTS))
    governor = _Setpoint(start.copy())
    commands = CommandedMotion(SimpleNamespace(model=None, data=None), governor)
    governor.values = start + 1e-3 * np.eye(len(COMMAND_JOINTS))[0]
    sample = commands.sample(1e-3)
    assert sample["franka/joint1"]["velocity"] == pytest.approx(1.)
    assert sample["franka/joint1"]["acceleration"] == pytest.approx(1e3)
    limits = {"joint_position_ranges": {}, "max_joint_speed": {"franka/joint1": 2.},
              "max_joint_acceleration": {"franka/joint1": 15.}}
    joint = {"name": "franka/joint1", "position": 0., "velocity": 9., "acceleration": 0., "limits": None}
    facts = commanded_facts([joint], sample, (), limits, tracked_geoms=frozenset())
    # The measured 9 rad/s is not judged; the commanded step breaks the acceleration limit.
    assert facts["joint_speeds_ok"] is True and facts["joint_accelerations_ok"] is False
    assert commanded_facts([joint], None, (), limits, tracked_geoms=frozenset())["joint_speeds_ok"] is None


def test_exact_convex_distance_clears_boxes_that_overlap():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="fixed" type="sphere" size=".15"/>
      <body pos=".25 .25 0"><joint type="slide" axis="0 0 1"/>
        <geom name="moving" type="sphere" size=".15"/>
      </body>
    </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    probe = ClearanceModel(model)
    probe.start(data.qpos, data.mocap_pos, data.mocap_quat)
    # Cubes around the spheres overlap; the spheres are 54 mm apart.
    assert probe.clear_pairs([(0, 1)], np.array([.001])).tolist() == [True]
    assert probe.clear_pairs([(0, 1)], np.array([.1])).tolist() == [False]
