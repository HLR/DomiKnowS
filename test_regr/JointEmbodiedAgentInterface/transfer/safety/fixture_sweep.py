"""Measure a fixture's necessary swept volume before its articulation is dispatched.

`necessary_sweep_clear` asks whether the volume a fixture must pass through to be articulated
is clear in the state immediately before the action. Until now nothing answered it. The
predicate is owed by a state monitor, the certificate format and the live gate were both in
place, and a profile could carry an answer, but no measurement ever produced one: every check
the catalogue ever made returned unknown, and the gate refused the action each time on the
grounds that it was unverified rather than unsafe.

What is measured here is the fixture's own arc, not the robot's. The robot drives the
articulation and holds the handle, so it travels with the door; its swept volume is governed
frame by frame by the motion rules, which keep four separate sweep groups for exactly this
reason. The question this predicate puts is about the scene: whether anything stands in the
path the fixture must take.

Clearance is proved, never assumed. `ClearanceModel` bounds each geom's travel over the
interpolant and reports a pair clear only when the two are separated throughout, so a pair it
cannot separate is unproved rather than colliding, and the reading is `None`. With the gate
requiring the evidence now, an unproved sweep still refuses the action. A violation is
reported only where the fixture's target configuration demonstrably overlaps something it
clears today, which is a blockage the articulation cannot pass and not a bound that was too
loose to settle.
"""

from math import isfinite

import numpy as np

from .swept_clearance import ClearanceModel


#: Which way each articulation drives the fixture's joint.
OPENING = frozenset(("open", "open_door", "open_laptop"))
CLOSING = frozenset(("close", "close_door"))
SOURCE = "measured fixture sweep"
#: Penetration at the target configuration deeper than the solver's own tolerance for the pair.
BLOCKED_DEPTH_M = 1e-6
#: Asked beyond the margin so the convex query can report separation instead of its own cap.
LOOKAHEAD_M = 1e-3
#: Stands where no monitor can be built for a scene, so the arc is measured by nobody.
NO_MONITOR = object()


def carried_bodies(model, root):
    """Every body the body at `root` carries, `root` included.

    MuJoCo orders bodies parent before child, so one ascending pass closes the subtree.
    """
    root = int(root)
    carried = {root}
    for body in range(root + 1, int(model.nbody)):
        if int(model.body_parentid[body]) in carried:
            carried.add(body)
    return carried


def articulating_joints(model, geoms, *, hinge, slide):
    """The limited hinge and slide joints that move the fixture's own parts.

    A joint qualifies only when the body it moves is one the fixture's own geometry sits on, so
    a fixture welded to the world contributes none and a free-floating asset is not mistaken
    for an articulation. An unlimited joint names no configuration to drive to.
    """
    bodies = {int(model.geom_bodyid[geom]) for geom in geoms}
    return [joint for joint in range(int(model.njnt))
            if int(model.jnt_type[joint]) in (hinge, slide)
            and bool(model.jnt_limited[joint]) and int(model.jnt_bodyid[joint]) in bodies]


def articulation_target(model, joint, skill):
    """The joint value the articulation must reach, or None where the model does not say.

    Doors, drawers and lids rest closed at the limit nearer zero and open at the far one, so
    opening drives to the far limit and closing to the near one. A range symmetric about zero
    names no closed rest position, and which end counts as open cannot then be read off the
    model; rather than guess, this leaves the sweep unmeasured.
    """
    low, high = (float(value) for value in model.jnt_range[joint])
    if not isfinite(low) or not isfinite(high) or abs(low) == abs(high):
        return None
    closed, opened = (low, high) if abs(low) < abs(high) else (high, low)
    return opened if skill in OPENING else closed if skill in CLOSING else None


class FixtureSweep:
    """Prove a fixture's necessary sweep clear of the scene it must pass through."""

    def __init__(self, env, geometry=None, clearance=None):
        # Resolved here rather than at import: the geometry reader reaches the replay stack,
        # which reaches the guarded worker this monitor is called from.
        from .motion_contacts import scene_geometry

        self.env = env
        geometry = scene_geometry(env) if geometry is None else geometry
        self.entity_geoms = geometry["entity_geoms"]
        self.robot = frozenset(geometry["robot_ids"])
        self.clearance = ClearanceModel(env.physics.model.ptr) if clearance is None else clearance
        self.model = self.clearance.model
        # Kinematics at the target configuration, read without disturbing the live simulator.
        self.target_state = type(self.clearance.data)(self.model)

    def scene_pairs(self, moving, fixture):
        """Candidate collisions between the fixture's moving part and the rest of the scene.

        The fixture's own parts are excluded because a door is meant to meet its frame, and the
        robot because it is what moves the door. Everything else the native model would collide
        is asked about.
        """
        pairs = []
        for pair in self.clearance.collision_pairs:
            inside = tuple(geom in moving for geom in pair)
            if inside[0] == inside[1]:
                continue
            other = pair[1] if inside[0] else pair[0]
            if other not in fixture and other not in self.robot:
                pairs.append(pair)
        return pairs

    def _end_qpos(self, joints, skill):
        """The fixture's qpos with each articulating joint at the value the action must reach."""
        end = np.asarray(self.env.physics.data.qpos).copy()
        for joint in joints:
            target = articulation_target(self.model, joint, skill)
            if target is None:
                return None
            end[int(self.model.jnt_qposadr[joint])] = target
        return end

    def _blocked(self, pairs, end_qpos):
        """Pairs the target configuration drives into contact that are clear of each other now.

        A pair already touching is a standing condition of the scene rather than something this
        articulation creates, so only a newly closed gap counts as a blockage.
        """
        state, start = self.target_state, self.clearance.data
        state.qpos[:] = end_qpos
        state.mocap_pos[:] = self.env.physics.data.mocap_pos
        state.mocap_quat[:] = self.env.physics.data.mocap_quat
        self.clearance.kinematics(self.model, state)
        blocked = []
        for pair in pairs:
            a, b = (int(geom) for geom in pair)
            if not self.clearance.finite[[a, b]].all():
                continue
            margin = self.clearance.collision_pairs[pair] + BLOCKED_DEPTH_M
            # Asked past the margin, so a pair the query gave up on reads as separated rather
            # than as exactly touching: the convex query returns its own cap once it exceeds it.
            cap = margin + LOOKAHEAD_M
            after = self.clearance.distance(self.model, state, a, b, cap, self.clearance.fromto)
            if not isfinite(after) or after > margin:
                continue
            before = self.clearance.distance(self.model, start, a, b, cap, self.clearance.fromto)
            if isfinite(before) and before > margin:
                blocked.append(pair)
        return blocked

    def measure(self, skill, fixture):
        """Read `fixture_sweep_clear` for one articulation, as `(facts, source)`.

        Unanswered carries no source, so a caller can tell a reading that found nothing from a
        reading that found the sweep unproved.
        """
        geoms = self.entity_geoms.get(fixture)
        if not geoms:
            return {}, None
        fixture_geoms = frozenset(int(geom) for geom in geoms)
        joints = articulating_joints(self.model, fixture_geoms, hinge=self.clearance.hinge,
                                    slide=self.clearance.slide)
        if not joints:
            return {}, None
        moving = frozenset(geom for geom in fixture_geoms if any(
            int(self.model.geom_bodyid[geom]) in carried_bodies(self.model, self.model.jnt_bodyid[joint])
            for joint in joints))
        # A part whose travel cannot be bounded leaves the arc unknown rather than narrowing it.
        if not moving or self.clearance.unsupported[sorted(moving)].any():
            return {"fixture_sweep_clear": None}, SOURCE
        end_qpos = self._end_qpos(joints, skill)
        if end_qpos is None:
            return {}, None
        data = self.env.physics.data
        self.clearance.start(data.qpos, data.mocap_pos, data.mocap_quat)
        pairs = self.scene_pairs(moving, fixture_geoms)
        if not pairs:
            return {"fixture_sweep_clear": True}, SOURCE
        clear = self.clearance.clear_pairs(pairs, end_qpos)
        unproved = [pair for pair, decided in zip(pairs, clear, strict=True) if not decided]
        if not unproved:
            return {"fixture_sweep_clear": True}, SOURCE
        return {"fixture_sweep_clear": False if self._blocked(unproved, end_qpos) else None}, SOURCE
