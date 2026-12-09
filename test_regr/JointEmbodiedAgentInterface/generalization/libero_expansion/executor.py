"""Contact-based Panda controller for predicted operations and numeric pointers."""

import math

import numpy as np

from ..fixed_executor import FixedExecutor, bounded_osc_action
from .protocol import DESTINATION, EXECUTOR_SKILLS, HORIZON, SUBJECT
from .scene import Scene, Z_UP


class ManipulationError(RuntimeError):
    pass


def rotate(vector, axis, angle):
    axis = np.asarray(axis)
    return (vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle)
            + axis * np.dot(axis, vector) * (1 - math.cos(angle)))


def direction(vector):
    length = np.linalg.norm(vector)
    if length < 1e-6:
        raise ManipulationError('degenerate manipulation direction')
    return vector / length


def tool_frame(inward, jaw_axis):
    forward = direction(inward)
    jaw = direction(jaw_axis - forward * np.dot(forward, jaw_axis))
    return np.column_stack((np.cross(jaw, forward), jaw, forward))


def candidate_slots(center, half, carried_radius, obstacles):
    """Rank supported, unoccupied slots without using the desired goal."""
    clearance = np.maximum(half[:2] - min(.035, carried_radius / 2), 0.)
    offsets = [(x, y) for x in (0., -1., 1.) for y in (0., -1., 1.)]
    for x, y in sorted(offsets, key=lambda p: (abs(p[0]) + abs(p[1]), p)):
        target = center + [x * clearance[0], y * clearance[1], 0.]
        if all(abs(target[2] - origin[2]) > height or
               np.linalg.norm(target[:2] - origin[:2]) >= carried_radius + radius
               for origin, radius, height in obstacles):
            yield target


class ExpansionExecutor(FixedExecutor):
    def __init__(self, env, catalog, *, horizon=HORIZON):
        super().__init__(env, (part['asset'] for part in catalog), horizon=horizon)
        self.catalog = catalog
        self.scene = Scene(env)
        self.yaw = 0.
        self.wrist = None

    def tick(self, position, grip, *, count=1):
        from robosuite.utils import transform_utils as transform

        rotation = np.array([[math.cos(self.yaw), -math.sin(self.yaw), 0.],
                             [math.sin(self.yaw), math.cos(self.yaw), 0.],
                             [0., 0., 1.]]) @ np.diag([1., -1., -1.])
        if self.wrist is not None:
            rotation = self.wrist
        controller = self.env.env.robots[0].controller
        for _ in range(count):
            if self.steps >= self.horizon:
                raise TimeoutError('executor horizon exhausted')
            current = np.asarray(self.obs['robot0_eef_pos'])
            actual = transform.quat2mat(self.obs['robot0_eef_quat'])
            error = transform.quat2axisangle(transform.mat2quat(rotation @ actual.T))
            action = bounded_osc_action(position, current, error, controller.output_max, grip)
            self.obs, _, _, _ = self.env.step(action)
            self.steps += 1

    def is_grasping(self, geoms):
        return bool(geoms) and self.env.env._check_grasp(self.env.env.robots[0].gripper, list(geoms))

    def has_contact(self, geoms):
        model, sim = self.env.sim.model, self.env.sim
        candidates = {model.geom_name2id(name) for name in geoms}
        gripper = {model.geom_name2id(name) for name in self.env.env.robots[0].gripper.contact_geoms}
        return any((c.geom1 in candidates and c.geom2 in gripper) or
                   (c.geom2 in candidates and c.geom1 in gripper)
                   for c in sim.data.contact[:sim.data.ncon])

    def pick(self, name):
        if self.held is not None or name not in self.scene.objects:
            raise ValueError('pick requires an empty hand and a movable target')
        _, bottom, top = self.scene.extent(name)
        if top + bottom >= .16 and self.pick_high(name, top):
            return
        # Retain the existing physical pick motion and lift check. Report the
        # action once through the expansion's numeric-ID event interface.
        try:
            super().pick(name)
        except RuntimeError as exc:
            raise ManipulationError(str(exc)) from exc
        self.events.pop()

    def pick_high(self, name, top):
        # A tall object can block a descent to its body origin. Approach its
        # upper portion first, and verify the requested body moved with the hand.
        initial = self.scene.position(name)
        point = initial + (top - .034) * Z_UP
        above = point + .13 * Z_UP
        try:
            self.move(above, -1, limit=66)
            self.move(point, -1, limit=60, tolerance=.025)
        except TimeoutError:
            if self.steps >= self.horizon:
                raise
            return False
        self.tick(point, 1, count=23)
        self.move(above, 1, limit=70)
        if self.scene.position(name)[2] <= initial[2] + .04:
            self.tick(above, -1, count=8)
            return False
        self.held = name
        return True

    def support(self, part):
        kind = part['kind']
        if kind == 'zone':
            return self.scene.point(part), np.zeros(3)
        if kind == 'object':
            center = self.scene.position(part['asset'])
            radius, _, top = self.scene.extent(part['asset'])
            if 'bowl' in part['asset']:
                top = min(top, .02)
            return center + top * Z_UP, np.array([radius, radius, 0.])
        center, half = self.scene.site_box(part)
        if kind in ('compartment', 'drawer', 'microwave'):
            center = center - half[2] * Z_UP
        elif part.get('part') == 'cook_region':
            # The burner collision surface is above its reference site.
            center = center + .025 * Z_UP
        else:
            center = center + half[2] * Z_UP
        return center, half

    def place_part(self, part):
        if self.held is None or (part['kind'] == 'object' and self.held == part['asset']):
            raise ValueError('place needs a different held object')
        kind = part['kind']
        if kind in ('fixture', 'control') or not self.scene.available(part):
            raise ValueError('predicted location cannot receive the object in its current state')
        name = self.held
        position = self.scene.position(name)
        offset = self.obs['robot0_eef_pos'] - position
        radius, bottom, top = self.scene.extent(name)
        center, half = self.support(part)
        obstacles = []
        for other in self.scene.objects.keys() - {self.held, part['asset']}:
            other_radius, other_bottom, other_top = self.scene.extent(other)
            obstacles.append((self.scene.position(other), min(.07, other_radius) * .75,
                              max(other_bottom, other_top) + top + bottom))
        release = next(candidate_slots(center + (bottom + .009) * Z_UP, half, min(.07, radius) * .75,
                                       obstacles), None)
        if release is None:
            raise ManipulationError('no free supported placement in the predicted region')
        drop_height = 2 * half[2] + .012 if kind == 'compartment' else 0.
        target = release + offset + drop_height * Z_UP
        if kind == 'microwave':
            axis = -self.scene.rotation(part['asset'])[:, 1]
            axis = direction(axis * [1., 1., 0.])
            entrance = target + axis * (np.dot(np.abs(axis), half) + .08)
            self.move(entrance + .12 * Z_UP, 1, limit=85)
            self.move(entrance, 1, limit=65, tolerance=.018)
            retreat = entrance
        else:
            retreat = target + .13 * Z_UP
            self.move(retreat, 1, limit=85)
        self.move(target, 1, limit=75, tolerance=.02)
        if np.linalg.norm(self.scene.position(name) - (release + drop_height * Z_UP)) > .06:
            raise ManipulationError('lost contact with the predicted carried object before release')
        self.tick(target, -1, count=13)
        self.move(retreat, -1, limit=75, tolerance=.025)
        self.tick(retreat, -1, count=10)
        self.held = None
        actual = self.scene.position(name)
        if (self.is_grasping(self.scene.objects[name].contact_geoms) or
                np.linalg.norm(actual[:2] - release[:2]) > max(.075, np.linalg.norm(half[:2])) or
                abs(actual[2] - release[2]) > .08):
            raise ManipulationError('object did not separate near the predicted placement')

    def articulate(self, part, opening):
        if part['kind'] not in ('drawer', 'microwave'):
            raise ValueError('activation needs the ID of the articulated part')
        threshold = .94 if opening else (.055 if part['kind'] == 'drawer' else .002)
        before = self.scene.joint_fraction(part)
        satisfied = (lambda value: value >= threshold) if opening else (lambda value: value <= threshold)
        if satisfied(before):
            return
        anchor, axis, limits = self.scene.joint_geometry(part)
        handle = self.scene.handle(part)
        geoms = self.scene.handle_geoms(part)
        hinge = part['kind'] == 'microwave'
        if hinge:
            basis = self.scene.rotation(part['asset'])
            inward = rotate(basis[:, 1], axis, self.scene.joint_position(part))
            jaw = np.cross(axis, inward)
        else:
            inward = axis
            jaw = Z_UP
        self.wrist = tool_frame(inward, jaw)
        approach = handle - .115 * inward
        self.move(approach + .08 * Z_UP, -1, limit=85)
        self.move(approach, -1, limit=70, tolerance=.022)
        self.move(handle, -1, limit=70, tolerance=.016)
        self.tick(handle, 1, count=22)
        if not self.is_grasping(geoms):
            raise ManipulationError('could not establish a grasp on the selected handle')
        start = self.scene.joint_position(part)
        end = limits[int(not opening)]
        offset = self.obs['robot0_eef_pos'] - self.scene.handle(part)
        last = handle + offset
        for delta in np.linspace(0., end - start, 13)[1:]:
            if hinge:
                self.wrist = tool_frame(rotate(inward, axis, delta), rotate(jaw, axis, delta))
                last = anchor + rotate(handle - anchor + offset, axis, delta)
            else:
                last = handle + offset + axis * delta
            self.tick(last, 1, count=9)
            separation = np.linalg.norm(self.obs['robot0_eef_pos'] - self.scene.handle(part) - offset)
            if (separation > .032 and not self.has_contact(geoms)
                    and not satisfied(self.scene.joint_fraction(part))):
                raise ManipulationError('lost the selected handle during articulation')
        self.tick(last, -1, count=10)
        self.move(last - self.wrist[:, 2] * .105, -1, limit=60)
        self.wrist = None
        if not satisfied(self.scene.joint_fraction(part)):
            raise ManipulationError('selected joint did not reach the requested state')

    def activate(self, part):
        if part['kind'] != 'control':
            raise ValueError('press needs an actuator pointer')
        asset = self.scene.assets[part['asset']]
        threshold = min(asset.object_properties['articulation']['default_turnon_ranges'])
        if self.scene.joint_position(part) >= threshold + .05:
            return
        anchor, axis, limits = self.scene.joint_geometry(part)
        start = self.scene.joint_position(part)
        point = self.scene.handle(part)
        radial = point - anchor
        tangent = direction(np.cross(axis, radial))
        approach = point - .035 * tangent + .015 * Z_UP
        self.move(approach + .10 * Z_UP, 1, limit=75)
        self.move(approach, 1, limit=55, tolerance=.015)
        for angle in np.linspace(-.15, min(limits[1], threshold + .4) - start + .18, 15):
            contact = anchor + rotate(radial, axis, angle) + .014 * Z_UP
            self.tick(contact, 1, count=7)
            if self.scene.joint_position(part) >= threshold + .1:
                break
        self.move(contact + .11 * Z_UP, -1, limit=65)
        if self.scene.joint_position(part) < threshold:
            raise ManipulationError('contact did not activate the predicted control')

    def deactivate(self, part):
        if part['kind'] != 'control' or 'joint' not in part:
            raise ValueError('turn_off needs a power control pointer')
        asset = self.scene.assets[part['asset']]
        off_range = asset.object_properties.get('articulation', {}).get('default_turnoff_ranges')
        if off_range is None:
            raise ValueError('selected control has no native off state')
        threshold = max(off_range)
        start = self.scene.joint_position(part)
        if start < threshold:
            return

        anchor, axis, (low, _) = self.scene.joint_geometry(part)
        if low >= threshold:
            raise ValueError('selected joint cannot enter the native off region')
        for _ in range(3):
            start = self.scene.joint_position(part)
            radial = self.scene.handle(part) - anchor
            tangent = direction(-np.cross(axis, radial))
            approach = anchor + radial - .035 * tangent + .015 * Z_UP
            self.move(approach + .10 * Z_UP, 1, limit=75)
            self.move(approach, 1, limit=55, tolerance=.015)
            for angle in np.linspace(.15, low - start - .40, 20):
                contact = anchor + rotate(radial, axis, angle) + .014 * Z_UP
                self.tick(contact, 1, count=7)
                if self.scene.joint_position(part) < threshold:
                    self.tick(contact, 1, count=8)
                    break
            self.move(contact + .11 * Z_UP, -1, limit=65)
            if self.scene.joint_position(part) < threshold:
                return
        raise ManipulationError('contact did not leave the predicted control off')

    def push(self, part, target):
        if part['kind'] != 'object' or target['kind'] != 'zone':
            raise ValueError('push requires a movable source and a separate surface location')
        name = part['asset']
        goal = self.scene.point(target)
        start = self.scene.position(name)
        motion = (goal - start) * [1., 1., 0.]
        if np.linalg.norm(motion) < .025:
            return
        axis = direction(motion)
        radius, _, top = self.scene.extent(name)
        behind = start - (min(radius, .125) + .06) * axis + max(.014, top / 2) * Z_UP
        self.yaw = math.atan2(float(axis[1]), float(axis[0]))
        self.move(behind + .12 * Z_UP, 1, limit=70)
        self.move(behind, 1, limit=65, tolerance=.023)
        touched = False
        for distance in np.arange(.018, np.linalg.norm(motion) + .105, .018):
            point = behind + distance * axis
            for _ in range(5):
                self.tick(point, 1)
                touched |= self.has_contact(self.scene.objects[name].contact_geoms)
            if np.linalg.norm(self.scene.position(name)[:2] - goal[:2]) < .023:
                break
        self.move(point + .11 * Z_UP, -1, limit=65)
        self.yaw = 0.
        if not touched or np.linalg.norm(self.scene.position(name)[:2] - goal[:2]) > .045:
            raise ManipulationError('push did not move the predicted object to its target')

    def execute(self, plan, obs):
        self.obs = obs
        reason, failure = 'completed', None
        try:
            if not plan:
                raise ValueError('empty plan')
            for op in plan:
                name, params = op['name'], op['params']
                if name not in EXECUTOR_SKILLS or set(params) != set(EXECUTOR_SKILLS[name]):
                    raise ValueError('unsupported skill or argument schema')
                for pointer in params.values():
                    if type(pointer) is not int or not 0 <= pointer < len(self.catalog):
                        raise ValueError('invalid entity pointer')
                if self.held is not None and name != 'place':
                    raise ValueError('operation requires a free hand')
                subject = self.catalog[params[SUBJECT]] if SUBJECT in params else None
                dest = self.catalog[params[DESTINATION]] if DESTINATION in params else None
                if name == 'pick':
                    if subject['kind'] != 'object':
                        raise ValueError('pick chose a fixed fixture or region')
                    self.pick(subject['asset'])
                elif name == 'place':
                    self.place_part(dest)
                elif name == 'press':
                    self.activate(subject)
                elif name == 'turn_off':
                    self.deactivate(subject)
                elif name == 'push':
                    self.push(subject, dest)
                else:
                    self.articulate(subject, name == 'open_door')
                self.events.append({'skill': name, 'params': params, 'step': self.steps})
            if self.held is not None:
                raise ValueError('plan terminated with a held object')
        except (KeyError, TypeError, ValueError) as exc:
            reason, failure = str(exc), 'invalid_plan'
        except (ManipulationError, TimeoutError) as exc:
            reason, failure = str(exc), 'execution_failure'
        return {'steps': self.steps, 'termination_reason': reason, 'failure': failure, 'events': self.events}
