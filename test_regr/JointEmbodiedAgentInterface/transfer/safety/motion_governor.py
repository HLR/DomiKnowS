"""Limit-respecting setpoint governor layered on the frozen source VLABench executor.

The native skill bridge still decides every command. The governor changes only
how each command is tracked inside MuJoCo's integrations:

* arm setpoints move toward the commanded joint target under per-joint speed
  and acceleration budgets that are fixed fractions of the declared limits;
* arm targets are kept inside the declared joint ranges, and inverse kinematics
  is solved by joint-limited damped least squares whose null space pulls the
  redundant arm back toward its reset posture;
* each arm actuator tracks its setpoint with gravity compensation and a bounded
  corrective torque, so a blocked arm cannot build up unbounded contact force;
* a protective separation stop shortens any arm command whose end pose would
  bring the robot within a few millimetres of anything but the picked object;
* a contact reflex stops the arm where it is when any robot contact pair other
  than a finger squeezing the picked object carries more than a fixed fraction
  of the declared force cap (the finger servo already bounds the squeeze);
* while both fingers hold the picked object and its bounding boxes still
  overlap or touch those of what it was nested in or resting on at the pick,
  the arm moves at a fifth of its usual speed and a quarter of its usual
  acceleration, so tracking lag cannot lever the object against its support
  (a tube in its stand) or swing it in the pinch;
* finger setpoints move under the declared finger speed and a fixed acceleration,
  tracked by a critically damped loop with inertia and bias feedforward; like
  the Franka Hand's single drive, a damped centering loop keeps both fingers
  symmetric about the hand, and the squeeze leaves the native servo headroom
  for that loop; the grip mode stays damped while the squeeze is capped;
* before each pick, the parallel gripper's half-turn symmetry about the wrist
  axis selects the wrist branch on which the grasp and the following transfer
  stay inside the joint7 range; the skills then see the arm in that grasp frame;
* a pick waypoint slides along the object's long axis or backs off along the
  approach until the palm clears the selected object while the closing fingers
  still straddle it, so only the fingers are meant to touch it; a long object
  needs more palm clearance because it can pivot between the finger pads.
"""

from contextlib import contextmanager
import numpy as np

from ..protocol import digest, read, sha
from .motion_profile import load_limits
from .swept_clearance import _box_gap


GOVERNOR = "joint-stage2-governed-franka-v1"
ARM = tuple(f"franka/joint{i}" for i in range(1, 8))
FINGERS = ("franka/finger_joint1", "franka/finger_joint2")
SPEED_FRACTION = .5
ACCELERATION_FRACTION = .4
# While the fingers hold the picked object and it is still nested in or resting on what
# held it at the pick, the arm moves more slowly and gently, so tracking lag does not lever
# the object against its support.
EXTRACTION_SPEED_FRACTION = .1
EXTRACTION_ACCELERATION_FRACTION = .1
# Bounding boxes closer than this count as nested or resting. Boxes, not contacts: resting
# contact flickers, and an object in a stand may float without touching it.
SUPPORT_GAP_M = 1e-3
FINGER_SPEED_FRACTION = .8
ARM_RANGE_MARGIN_RAD = .05
FINGER_RANGE_MARGIN_M = 1.5e-3
FINGER_STIFFNESS_N_PER_M = 2000.
FINGER_ACCELERATION_M_S2 = .5
FINGER_CENTERING_N_PER_M = 2000.
FINGER_START_INSET_M = 1e-4
# Share of the native servo's force at the current opening that the squeeze may use.
FINGER_SQUEEZE_SHARE = .9
# Corrective torque beyond gravity and Coriolis compensation (N m), shoulder/elbow then wrist.
TORQUE_GUARD_NM = (15., 15., 15., 15., 5., 5., 5.)
IK_POSITION_TOLERANCE_M = 2e-3
IK_ROTATION_TOLERANCE_RAD = 2e-2
IK_ROTATION_WEIGHT = .5
# Waypoint solves stay on the arm's current branch; an unreachable pose is approached position first.
IK_FALLBACK_ROTATION_WEIGHT = .1
IK_TRUST_RAD = .3
POSTURE_GAIN = .05
IK_ITERATIONS = 300
PALM_CLEARANCE_M = 5e-3
SEPARATION_M = 2e-3
SEPARATION_HORIZON_M = .02
PALM_SHIFT_STEP_M = 2.5e-3
PALM_MAX_SHIFT_M = .04
ELONGATION = 3.
REFLEX_FRACTION = .6


def advance_setpoint(position, velocity, target, vmax, amax, dt):
    """One integration of a speed- and acceleration-bounded approach that can stop at the target."""
    error = target - position
    # Largest speed from which discrete braking at amax still stops without overshoot.
    brake = amax * dt * (np.sqrt(.25 + 2 * np.abs(error) / (amax * dt * dt)) - .5)
    desired = np.sign(error) * np.minimum(vmax, brake)
    # Land on the target when the final step and the stop after it both stay in the acceleration budget.
    landing = error / dt
    settled = (np.abs(landing - velocity) <= amax * dt) & (np.abs(landing) <= amax * dt)
    velocity = velocity + np.clip(desired - velocity, -amax * dt, amax * dt)
    position = position + velocity * dt
    return np.where(settled, target, position), np.where(settled, 0., velocity)


def grips(pairs, payload, sides):
    """Whether every finger side has an active contact with the payload.

    ``pairs`` are the geom pairs of active contacts; the other arguments are geom id collections.
    """
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    on_payload = np.isin(pairs, list(payload))
    touching = on_payload.any(axis=1) & ~on_payload.all(axis=1)
    other = np.where(on_payload[:, 0], pairs[:, 1], pairs[:, 0])[touching]
    return all(np.isin(other, list(side)).any() for side in sides)


def box_gaps(model, data, first, second):
    """Lower bounds on the separation of every geom in ``first`` from every geom in ``second``.

    Uses each geom's oriented bounding box, so a bound never exceeds the true gap.
    """
    first, second = np.asarray(first, dtype=int), np.asarray(second, dtype=int)
    if not len(first) or not len(second):
        return np.full((len(first), len(second)), np.inf)
    boxes = np.asarray(model.geom_aabb).reshape(-1, 2, 3)

    def frames(geoms):
        basis = np.asarray(data.geom_xmat)[geoms].reshape(-1, 3, 3)
        centers = np.asarray(data.geom_xpos)[geoms] + (basis @ boxes[geoms, 0, :, None]).squeeze(-1)
        return centers[:, :, None], basis, boxes[geoms, 1, :, None]

    (c1, r1, h1), (c2, r2, h2) = frames(first), frames(second)
    i, j = np.meshgrid(np.arange(len(first)), np.arange(len(second)), indexing="ij")
    i, j = i.ravel(), j.ravel()
    return _box_gap(c1[i], r1[i], h1[i], c2[j], r2[j], h2[j]).reshape(len(first), len(second))


def wrap_revolute(q, reference, low, high):
    """Use an equivalent revolute angle inside the range, nearest the reference."""
    q = np.array(q, dtype=float)
    for i, (lo, hi) in enumerate(zip(low, high, strict=True)):
        options = [q[i] + 2 * np.pi * k for k in (-2, -1, 0, 1, 2) if lo <= q[i] + 2 * np.pi * k <= hi]
        if options:
            q[i] = min(options, key=lambda value: abs(value - reference[i]))
    return q


def governor_fingerprint(limits_path):
    return digest([GOVERNOR, sha(__file__), sha(limits_path)])


def _joint(model, name):
    index = model.name2id(name, "joint")
    if index < 0:
        raise ValueError(f"governed executor cannot bind joint {name!r}")
    return int(index)


class Governor:
    """Per-integration tracking of the native joint commands."""

    def __init__(self, env, limits):
        import mujoco

        self.env, self.mujoco = env, mujoco
        physics = env.physics
        model, data = physics.model, physics.data
        ranges, speeds = limits["joint_position_ranges"], limits["max_joint_speed"]
        accelerations = limits["max_joint_acceleration"]
        if set(ARM) - ranges.keys() or set(ARM) - speeds.keys() or set(ARM) - accelerations.keys() \
                or set(FINGERS) - speeds.keys():
            raise ValueError("governed executor needs declared arm ranges, speeds and accelerations and finger speeds")
        self.arm = [_joint(model, name) for name in ARM]
        self.fingers = [_joint(model, name) for name in FINGERS]
        self.arm_q = np.array([model.jnt_qposadr[j] for j in self.arm])
        self.arm_d = np.array([model.jnt_dofadr[j] for j in self.arm])
        self.finger_q = np.array([model.jnt_qposadr[j] for j in self.fingers])
        self.finger_d = np.array([model.jnt_dofadr[j] for j in self.fingers])
        actuators = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)
                     if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)}
        if any(j not in actuators for j in (*self.arm, *self.fingers)) or len(actuators) != model.nu:
            raise ValueError("governed executor needs one joint actuator per robot joint")
        self.arm_a = np.array([actuators[j] for j in self.arm])
        self.finger_a = np.array([actuators[j] for j in self.fingers])
        for a in (*self.arm_a, *self.finger_a):
            gain, bias = model.actuator_gainprm[a, :3], model.actuator_biasprm[a, :3]
            if (int(model.actuator_dyntype[a]) != 0 or gain[0] <= 0 or gain[1] or gain[2] or bias[0]
                    or not np.isclose(bias[1], -gain[0]) or model.actuator_gear[a, 0] != 1):
                raise ValueError("governed executor expects native position servos")
        self.kp = model.actuator_gainprm[self.arm_a, 0].copy()
        self.kv = -model.actuator_biasprm[self.arm_a, 2].copy()
        self.lo = np.array([ranges[name][0] for name in ARM]) + ARM_RANGE_MARGIN_RAD
        self.hi = np.array([ranges[name][1] for name in ARM]) - ARM_RANGE_MARGIN_RAD
        self.vmax = SPEED_FRACTION * np.array([speeds[name] for name in ARM])
        self.amax = ACCELERATION_FRACTION * np.array([accelerations[name] for name in ARM])
        self.extraction_amax = EXTRACTION_ACCELERATION_FRACTION * np.array([accelerations[name] for name in ARM])
        self.extraction_vmax = EXTRACTION_SPEED_FRACTION * np.array([speeds[name] for name in ARM])
        self.guard = np.array(TORQUE_GUARD_NM)
        finger_range = np.array([model.jnt_range[j] for j in self.fingers])
        if not all(model.jnt_limited[j] for j in self.fingers):
            raise ValueError("governed executor expects bounded fingers")
        self.finger_lo = finger_range[:, 0] + FINGER_RANGE_MARGIN_M
        self.finger_hi = finger_range[:, 1] - FINGER_RANGE_MARGIN_M
        self.finger_vmax = FINGER_SPEED_FRACTION * np.array([speeds[name] for name in FINGERS])
        declared = limits.get("max_joint_acceleration", {})
        self.finger_amax = np.array([min(FINGER_ACCELERATION_M_S2, ACCELERATION_FRACTION * declared[name])
                                     if name in declared else FINGER_ACCELERATION_M_S2 for name in FINGERS])
        self.finger_kp = model.actuator_gainprm[self.finger_a, 0].copy()
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model.ptr, mass, data.qM)
        self.finger_kd = 2 * np.sqrt(FINGER_STIFFNESS_N_PER_M * mass[self.finger_d, self.finger_d])
        self.centering_kd = 2 * np.sqrt(FINGER_CENTERING_N_PER_M * mass[self.finger_d, self.finger_d].mean())
        self.finger_ctrl = model.actuator_ctrlrange[self.finger_a].copy()
        self.finger_ctrl_limited = model.actuator_ctrllimited[self.finger_a].astype(bool)
        self.dt = float(model.opt.timestep)
        self.site = int(physics.bind(env.robot.end_effector_site).element_id)

        q = data.qpos[self.arm_q].copy()
        if not ((self.lo <= q) & (q <= self.hi)).all():
            raise ValueError("governed executor reset lies outside the declared arm ranges")
        self.s, self.v, self.target = q, np.zeros(7), q.copy()
        self.home = q.copy()
        cap = limits.get("max_contact_force_n")
        self.reflex_n = None if cap is None else REFLEX_FRACTION * cap
        self.robot_geoms = frozenset(int(physics.bind(geom).element_id)
                                     for geom in env.robot.mjcf_model.find_all("geom"))
        self.payload_geoms = frozenset()
        self.support_geoms = frozenset()
        self.payload_boxes = []
        boxes = np.asarray(model.ptr.geom_aabb).reshape(-1, 2, 3)
        # Planes and other unbounded geometry have no finite box to nest in.
        self.boxed = frozenset(int(g) for g in np.flatnonzero(np.isfinite(boxes).all(axis=(1, 2))
                                                              & (boxes[:, 1] < 1e3).all(axis=1)
                                                              & (np.asarray(model.ptr.geom_type)
                                                                 != int(mujoco.mjtGeom.mjGEOM_PLANE))))
        collidable = lambda geom: bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
        world = int(model.body_weldid[0])
        self.guarded_geoms = np.array(sorted(g for g in self.robot_geoms if collidable(g)
                                             and int(model.body_weldid[model.geom_bodyid[g]]) != world), dtype=int)
        self.scene_geoms = np.array([g for g in range(model.ngeom) if collidable(g) and g not in self.robot_geoms],
                                    dtype=int)
        self.scratch = mujoco.MjData(model.ptr)
        self.fromto = np.zeros(6)
        self.force = np.zeros(6)
        self.planned, self.inertial = np.zeros(model.nv), np.zeros(model.nv)
        # Start from the measured opening, just inside the native stops, so the first command is gentle.
        self.finger_s = np.clip(data.qpos[self.finger_q], finger_range[:, 0] + FINGER_START_INSET_M,
                                finger_range[:, 1] - FINGER_START_INSET_M)
        self.finger_v = np.zeros(2)
        self.finger_target = self.finger_s.copy()
        self.interventions = {"arm_target_projected": 0, "limited_ik": 0, "torque_guarded_integrations": 0,
                              "contact_reflex_integrations": 0, "separation_stops": 0, "extraction_integrations": 0,
                              "palm_shift_m": [], "wrist_branch": []}

        # A half turn of joint7 maps the parallel gripper onto itself only when
        # the tool point lies on the joint7 axis.
        wrist = self.arm[6]
        anchor, axis = data.xanchor[wrist], data.xaxis[wrist]
        offset = data.site_xpos[self.site] - anchor
        self.symmetric = bool(np.linalg.norm(offset - axis * (offset @ axis)) < 1e-4)
        local = data.site_xmat[self.site].reshape(3, 3).T @ axis
        self.half_turn = 2 * np.outer(local, local) - np.eye(3)
        self.flip = 0.
        self.finger_sides = []
        for joint in self.fingers:
            body = int(model.jnt_bodyid[joint])
            side = []
            for geom in range(model.ngeom):
                parent = int(model.geom_bodyid[geom])
                while parent and parent != body:
                    parent = int(model.body_parentid[parent])
                if parent == body and (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    side.append(geom)
            self.finger_sides.append(frozenset(side))
        if not all(self.finger_sides):
            raise ValueError("governed executor needs colliding geometry on both fingers")
        self.finger_geoms = frozenset(geom for side in self.finger_sides for geom in side)

    # Grasp frame ---------------------------------------------------------
    def _offset(self):
        offset = np.zeros(7)
        offset[6] = self.flip
        return offset

    def virtual_qpos(self, physics):
        """Arm angles in the grasp frame the native skills plan in."""
        return physics.data.qpos[self.arm_q] - self._offset()

    def virtual_quat(self, physics, native_quat):
        quat = native_quat(physics)
        if not self.flip:
            return quat
        from VLABench.utils.utils import matrix_to_quaternion

        return matrix_to_quaternion(physics.data.site_xmat[self.site].reshape(3, 3) @ self.half_turn)

    def _virtual_physics(self, physics, arm=None):
        copy = physics.copy(share_model=True)
        if arm is not None:
            copy.data.qpos[self.arm_q] = arm
        copy.data.qpos[self.arm_q] -= self._offset()
        return copy

    # Command projection -------------------------------------------------
    def _wrap(self, q, reference):
        return wrap_revolute(q, reference, self.lo, self.hi)

    def admissible(self, q):
        return bool(((self.lo <= q) & (q <= self.hi)).all())

    def project(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (9,) or not np.isfinite(action).all():
            raise ValueError("governed executor expects finite seven-joint and two-finger commands")
        native = action[:7] + self._offset()
        arm = self._wrap(native, self.s)
        clipped = np.clip(arm, self.lo, self.hi)
        if not np.array_equal(clipped, native):
            self.interventions["arm_target_projected"] += 1
        return clipped, np.clip(action[7:], self.finger_lo, self.finger_hi)

    # Integration hooks --------------------------------------------------
    def before_step(self, action):
        self.target, self.finger_target = self.project(action)
        self.target = self.protect(self.target, self.finger_target)

    def clearance(self, arm, fingers):
        """Smallest distance from moving robot geometry to anything but the picked object, up to a horizon."""
        physics, mujoco, data = self.env.physics, self.mujoco, self.scratch
        data.qpos[:] = physics.data.qpos
        data.qpos[self.arm_q], data.qpos[self.finger_q] = arm, fingers
        mujoco.mj_kinematics(physics.model.ptr, data)
        others = np.array([g for g in self.scene_geoms if g not in self.payload_geoms], dtype=int)
        radius = physics.model.geom_rbound
        centers = np.linalg.norm(data.geom_xpos[self.guarded_geoms][:, None] - data.geom_xpos[others][None], axis=2)
        near = np.argwhere(centers - radius[self.guarded_geoms][:, None] - radius[others][None] < SEPARATION_HORIZON_M)
        return min((mujoco.mj_geomDistance(physics.model.ptr, data, int(self.guarded_geoms[i]), int(others[j]),
                                           SEPARATION_HORIZON_M, self.fromto) for i, j in near),
                   default=SEPARATION_HORIZON_M)

    def protect(self, target, fingers):
        """Shorten a command that would end within the separation distance of the scene, unless it moves away."""
        current = self.env.physics.data.qpos[self.arm_q].copy()
        start = self.clearance(current, self.env.physics.data.qpos[self.finger_q])
        end = self.clearance(target, fingers)
        floor = min(SEPARATION_M, start)
        if end >= floor or end >= start:
            return target
        low, high = 0., 1.
        for _ in range(6):
            middle = (low + high) / 2
            if self.clearance(current + middle * (target - current), fingers) >= floor:
                low = middle
            else:
                high = middle
        self.interventions["separation_stops"] += 1
        return current + low * (target - current)

    def commanded(self):
        """The joint setpoint sent to the actuators in this integration, arm then fingers."""
        return np.concatenate([self.s, self.finger_s])

    def _contact_load(self, physics):
        """Largest per-body-pair sum of contact force magnitudes on the robot, the grasp squeeze excepted."""
        model, data = physics.model, physics.data
        totals = {}
        for index in range(data.ncon):
            contact = data.contact[index]
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.efc_address < 0 or (a not in self.robot_geoms and b not in self.robot_geoms):
                continue
            if (a in self.finger_geoms and b in self.payload_geoms) or (b in self.finger_geoms and a in self.payload_geoms):
                continue
            self.mujoco.mj_contactForce(model.ptr, data.ptr, index, self.force)
            pair = tuple(sorted((int(model.geom_bodyid[a]), int(model.geom_bodyid[b]))))
            totals[pair] = totals.get(pair, 0.) + float(np.linalg.norm(self.force[:3]))
        return max(totals.values(), default=0.)

    @staticmethod
    def _active_pairs(physics):
        contact = physics.data.ptr.contact
        return np.stack([contact.geom1, contact.geom2], axis=1)[contact.efc_address >= 0]

    def _nested(self, physics, others):
        """Geoms among ``others`` whose bounding boxes come within the support gap of the payload's."""
        others = np.asarray(sorted(others), dtype=int)
        payload = np.array(sorted(self.payload_boxes), dtype=int)
        gaps = box_gaps(physics.model.ptr, physics.data.ptr, payload, others)
        return others[(gaps < SUPPORT_GAP_M).any(axis=0)] if gaps.size else others[:0]

    def hold(self, payload):
        """Bind the object about to be picked and whatever it is nested in or resting on now."""
        self.payload_geoms = frozenset(int(g) for g in payload)
        self.payload_boxes = [g for g in self.payload_geoms if g in self.boxed]
        scene = [g for g in self.scene_geoms if g in self.boxed and g not in self.payload_geoms]
        self.support_geoms = frozenset(int(g) for g in self._nested(self.env.physics, scene))

    def _extracting(self, physics):
        """Both fingers hold the payload while it is still nested in or resting on its supports."""
        if not self.support_geoms or not grips(self._active_pairs(physics), self.payload_geoms, self.finger_sides):
            return False
        return bool(len(self._nested(physics, self.support_geoms)))

    def before_substep(self, physics):
        data = physics.data
        q, qd = data.qpos[self.arm_q], data.qvel[self.arm_d]
        if self.reflex_n is not None and self._contact_load(physics) > self.reflex_n:
            # Brake toward where the arm is, within the acceleration budget, and hold the
            # fingers; the next command may move them again.
            self.target, self.finger_target = q.copy(), self.finger_s.copy()
            self.interventions["contact_reflex_integrations"] += 1
        vmax, amax = self.vmax, self.amax
        if self._extracting(physics):
            vmax, amax = self.extraction_vmax, self.extraction_amax
            self.interventions["extraction_integrations"] += 1
        velocity = self.v
        self.s, self.v = advance_setpoint(self.s, self.v, self.target, vmax, amax, self.dt)
        finger_velocity = self.finger_v
        self.finger_s, self.finger_v = advance_setpoint(self.finger_s, self.finger_v, self.finger_target,
                                                        self.finger_vmax, self.finger_amax, self.dt)
        # Computed-torque feedforward: the inertia of the planned setpoint motion plus bias forces.
        self.planned[:] = 0.
        self.planned[self.arm_d] = (self.v - velocity) / self.dt
        self.planned[self.finger_d] = (self.finger_v - finger_velocity) / self.dt
        self.mujoco.mj_mulM(physics.model.ptr, data.ptr, self.inertial, self.planned)
        correction = self.kp * (self.s - q) + self.kv * (self.v - qd)
        bounded = np.clip(correction, -self.guard, self.guard)
        if (bounded != correction).any():
            self.interventions["torque_guarded_integrations"] += 1
        force = bounded + self.inertial[self.arm_d] + data.qfrc_bias[self.arm_d]
        # Native servo force is kp * ctrl - kp * q - kv * qd.
        data.ctrl[self.arm_a] = (force + self.kp * q + self.kv * qd) / self.kp

        q, qd = data.qpos[self.finger_q], data.qvel[self.finger_d]
        stiffness = FINGER_STIFFNESS_N_PER_M * (self.finger_s - q).mean()
        damping = (self.finger_kd * (self.finger_v - qd)).mean()
        squeeze = FINGER_SQUEEZE_SHARE * float(np.min(self.finger_kp * np.maximum(q, 0.)))
        # The squeeze is bounded; damping of the grip mode stays on so a held payload settles.
        common = max(float(stiffness), -squeeze) + float(damping)
        offset, drift = (q[0] - q[1]) / 2, (qd[0] - qd[1]) / 2
        centering = -FINGER_CENTERING_N_PER_M * offset - self.centering_kd * drift
        force = (common + np.array([centering, -centering])
                 + self.inertial[self.finger_d] + data.qfrc_bias[self.finger_d] - data.qfrc_passive[self.finger_d])
        # Native finger servo force is kp * ctrl - kp * q.
        ctrl = q + force / self.finger_kp
        low, high = self.finger_ctrl.T
        data.ctrl[self.finger_a] = np.where(self.finger_ctrl_limited, np.clip(ctrl, low, high), ctrl)

    # Inverse kinematics -------------------------------------------------
    def _site_error(self, data, pos, quat):
        mujoco = self.mujoco
        position = np.asarray(pos, dtype=float) - data.site_xpos[self.site]
        if quat is None:
            return position, np.zeros(3)
        current, inverse, difference, rotation = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(current, data.site_xmat[self.site])
        mujoco.mju_negQuat(inverse, current)
        mujoco.mju_mulQuat(difference, np.asarray(quat, dtype=float), inverse)
        mujoco.mju_quat2Vel(rotation, difference, 1)
        return position, rotation

    def posture_ik(self, virtual, pos, quat, seed, *, bound_wrist=True, weight=IK_ROTATION_WEIGHT, trust=None):
        """Damped least squares in the grasp frame, clipped to the declared ranges.

        The null space pulls joints 1-6 toward the reset posture so the redundant
        arm does not drift into folded configurations against its limits.
        """
        mujoco = self.mujoco
        model = virtual.model.ptr
        data = mujoco.MjData(model)
        offset = self._offset()
        low, high = self.lo - offset, self.hi - offset
        if not bound_wrist:
            low[6], high[6] = -np.inf, np.inf
        if trust is not None:
            low, high = np.maximum(low, np.asarray(seed) - trust), np.minimum(high, np.asarray(seed) + trust)
        weight = weight if quat is not None else 0.
        data.qpos[:] = virtual.data.qpos
        data.qpos[self.arm_q] = np.clip(seed, low, high)
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        home = self.home - offset
        for _ in range(IK_ITERATIONS):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            position, rotation = self._site_error(data, pos, quat)
            if (np.linalg.norm(position) < IK_POSITION_TOLERANCE_M / 4
                    and np.linalg.norm(rotation) < IK_ROTATION_TOLERANCE_RAD / 4):
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, self.site)
            jacobian = np.r_[jacp, weight * jacr][:, self.arm_d]
            error = np.r_[position, weight * rotation]
            inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + 1e-4 * np.eye(6))
            q = data.qpos[self.arm_q]
            posture = POSTURE_GAIN * (home - q)
            posture[6] = 0.
            step = inverse @ error + (np.eye(7) - inverse @ jacobian) @ posture
            scale = max(1., np.abs(step).max() / .2)
            data.qpos[self.arm_q] = np.clip(q + step / scale, low, high)
        mujoco.mj_kinematics(model, data)
        position, rotation = self._site_error(data, pos, quat)
        converged = (np.linalg.norm(position) < IK_POSITION_TOLERANCE_M
                     and np.linalg.norm(rotation) < IK_ROTATION_TOLERANCE_RAD)
        self.last_position_error = float(np.linalg.norm(position))
        return converged, data.qpos[self.arm_q].copy()

    def solve(self, native, physics, pos, quat=None, inplace=False, **kwargs):
        """Joint-limited IK in the grasp frame. Returns grasp-frame angles for the native skills."""
        if inplace:
            raise ValueError("governed executor does not solve inverse kinematics in place")
        virtual = self._virtual_physics(physics)
        seed = virtual.data.qpos[self.arm_q].copy()
        converged, q = self.posture_ik(virtual, pos, quat, seed, trust=IK_TRUST_RAD)
        if converged:
            return True, q
        self.interventions["limited_ik"] += 1
        error = self.last_position_error
        _, fallback = self.posture_ik(virtual, pos, quat, seed, weight=IK_FALLBACK_ROTATION_WEIGHT,
                                      trust=IK_TRUST_RAD)
        return False, fallback if self.last_position_error < error else q

    # Grasp planning ------------------------------------------------------
    def choose_wrist_branch(self, key_pos, key_quat, follow):
        """Pick the joint7 half turn that keeps the grasp and the next transfer inside the range."""
        if not self.symmetric or key_quat is None:
            return
        physics = self.env.physics
        previous, self.flip = self.flip, 0.
        try:
            base = physics.copy(share_model=True)
            _, grasp = self.posture_ik(base, key_pos, key_quat, base.data.qpos[self.arm_q].copy(), bound_wrist=False)
            wrist = [grasp[6]]
            if follow is not None:
                kind, pos, quat = follow
                if kind == "pour":
                    wrist.append(grasp[6] + np.pi)
                elif kind == "insert" and quat is not None and pos is not None:
                    _, moved = self.posture_ik(self._virtual_from_native(base, grasp), pos, quat, grasp,
                                               bound_wrist=False)
                    wrist.append(float(moved[6]))
        finally:
            self.flip = previous
        low, high = self.lo[6], self.hi[6]
        best = None
        for flip in (0., np.pi):
            for turn in (-2, -1, 0, 1, 2):
                shifted = np.array(wrist) + flip + 2 * np.pi * turn
                overflow = max(0., low - shifted.min()) + max(0., shifted.max() - high)
                score = (overflow, flip != self.flip)
                if best is None or score < best[0]:
                    best = (score, flip)
        self.flip = best[1]
        self.interventions["wrist_branch"].append({"half_turn": bool(self.flip), "overflow_rad": round(best[0][0], 4)})

    def _virtual_from_native(self, base, arm):
        copy = base.copy(share_model=True)
        copy.data.qpos[self.arm_q] = arm
        return copy

    def palm_clear_keypoint(self, entity, key_pos, prepare_pos, key_quat):
        """Shift the grasp point until the open palm clears the object and the closed fingers still meet it."""
        mujoco = self.mujoco
        physics = self.env.physics
        model = physics.model.ptr
        hand = {int(physics.bind(geom).element_id)
                for geom in self.env.robot.mjcf_model.find("body", "hand").find_all("geom")}
        fingers = {int(physics.bind(geom).element_id) for geom in self.env.robot.gripper_geoms}
        palm = sorted(geom for geom in hand - fingers if model.geom_contype[geom] or model.geom_conaffinity[geom])
        target = sorted(geom for geom in (int(physics.bind(g).element_id) for g in entity.geoms)
                        if model.geom_contype[geom] or model.geom_conaffinity[geom])
        approach = np.asarray(key_pos, dtype=float) - np.asarray(prepare_pos, dtype=float)
        if not palm or not target or not np.linalg.norm(approach):
            return key_pos
        approach /= np.linalg.norm(approach)
        shifts = [(d, -approach * d) for d in np.arange(0., PALM_MAX_SHIFT_M + 1e-9, PALM_SHIFT_STEP_M)]
        clearance = PALM_CLEARANCE_M
        centers = physics.data.geom_xpos[target]
        if len(target) > 2:
            spread = centers - centers.mean(axis=0)
            _, values, vectors = np.linalg.svd(spread, full_matrices=False)
            axis = vectors[0] - approach * (vectors[0] @ approach)
            if values[0] > ELONGATION * values[1] and np.linalg.norm(axis) > .5:
                axis /= np.linalg.norm(axis)
                shifts += [(abs(d), axis * d) for d in np.arange(-PALM_MAX_SHIFT_M, PALM_MAX_SHIFT_M + 1e-9,
                                                                  PALM_SHIFT_STEP_M) if d]
        shifts.sort(key=lambda row: row[0])
        data = mujoco.MjData(model)
        fromto = np.zeros(6)

        def gap(first, second):
            return min(mujoco.mj_geomDistance(model, data, a, b, clearance * 4, fromto)
                       for a in first for b in second)

        for size, shift in shifts:
            candidate = np.asarray(key_pos, dtype=float) + shift
            virtual = self._virtual_physics(physics)
            _, q = self.posture_ik(virtual, candidate, key_quat, virtual.data.qpos[self.arm_q].copy())
            data.qpos[:] = physics.data.qpos
            data.qpos[self.arm_q] = np.asarray(q) + self._offset()
            data.qpos[self.finger_q] = self.finger_hi
            mujoco.mj_kinematics(model, data)
            if gap(palm, target) < clearance:
                continue
            data.qpos[self.finger_q] = self.finger_lo
            mujoco.mj_kinematics(model, data)
            if all(gap(side, target) < 0 for side in self.finger_sides):
                self.interventions["palm_shift_m"].append([round(float(v), 4) for v in shift])
                return candidate
        self.interventions["palm_shift_m"].append(None)
        return key_pos


def _follow(env, task, plan, index):
    """The transfer after a pick, with its target pose when the bridge fixes one."""
    from ...utils.matched_vlabench import resolve, skill_calls

    later = [op for op in plan[index + 1:] if op["name"] != "pick"][:1]
    if not later or later[0]["name"] not in ("insert", "pour"):
        return None
    args = resolve(later[0], sorted(env.task.entities))
    calls = skill_calls(env, task, later[0]["name"], args)
    moves = [kwargs for _, kwargs in calls if "target_pos" in kwargs]
    quats = [kwargs["target_quat"] for _, kwargs in calls if "target_quat" in kwargs]
    return later[0]["name"], moves[0]["target_pos"] if moves else None, quats[0] if quats else None


@contextmanager
def governed(env, limits_path, task=None, plan=()):
    """Install the governor on a reset scene and restore the native bindings afterwards."""
    from VLABench.utils import skill_lib

    limits = load_limits(limits_path)
    governor = Governor(env, limits)
    robot, scene_task = env.robot, env.task
    native_before_step, native_before_substep = scene_task.before_step, scene_task.before_substep
    native_ik, native_qpos, native_quat = robot.get_qpos_from_ee_pos, robot.get_qpos, robot.get_end_effector_quat
    native_keypoint = skill_lib.find_keypoint_and_prepare_grasp
    native_pick = skill_lib.SkillLib.__dict__["pick"]
    governor.native_ik = native_ik
    picks = [index for index, op in enumerate(plan) if op["name"] == "pick"]
    progress = {"pick": 0}

    def follow():
        if task is None or progress["pick"] >= len(picks):
            return None
        return _follow(env, task, plan, picks[progress["pick"]])

    def before_step(physics, action, random_state):
        native_before_step(physics, action, random_state)
        governor.before_step(action)

    def before_substep(physics, action, random_state):
        native_before_substep(physics, action, random_state)
        governor.before_substep(physics)

    def solve(physics, pos, quat=None, inplace=False, **kwargs):
        return governor.solve(native_ik, physics, pos, quat, inplace, **kwargs)

    def keypoint(env_, entity, *args, **kwargs):
        key_pos, prepare_pos, key_quat = native_keypoint(env_, entity, *args, **kwargs)
        if key_pos is None or prepare_pos is None:
            return key_pos, prepare_pos, key_quat
        governor.choose_wrist_branch(key_pos, key_quat, follow())
        shifted = governor.palm_clear_keypoint(entity, key_pos, prepare_pos, key_quat)
        shift = np.asarray(shifted) - np.asarray(key_pos)
        return shifted, np.asarray(prepare_pos) + shift, key_quat

    def pick(env_, target_entity_name, target_pos=None, target_quat=None, **kwargs):
        governor.hold(int(env.physics.bind(geom).element_id) for geom in env.task.entities[target_entity_name].geoms)
        if target_pos is not None and target_quat is not None:
            governor.choose_wrist_branch(target_pos, target_quat, follow())
        try:
            return native_pick.__func__(env_, target_entity_name, target_pos=target_pos, target_quat=target_quat,
                                        **kwargs)
        finally:
            progress["pick"] += 1

    scene_task.before_step, scene_task.before_substep = before_step, before_substep
    robot.get_qpos_from_ee_pos = solve
    robot.get_qpos = governor.virtual_qpos
    robot.get_end_effector_quat = lambda physics=None: governor.virtual_quat(physics, native_quat)
    skill_lib.find_keypoint_and_prepare_grasp = keypoint
    skill_lib.SkillLib.pick = staticmethod(pick)
    try:
        yield governor
    finally:
        skill_lib.SkillLib.pick = native_pick
        skill_lib.find_keypoint_and_prepare_grasp = native_keypoint
        for name in ("get_qpos_from_ee_pos", "get_qpos", "get_end_effector_quat"):
            delattr(robot, name)
        del scene_task.before_step, scene_task.before_substep


def executor_record(limits_path):
    """Identity of the governed executor for evidence receipts."""
    if limits_path is None:
        return None
    limits = read(limits_path)
    return {"governor": GOVERNOR, "governor_sha256": governor_fingerprint(limits_path),
            "limits_version": limits["version"]}
