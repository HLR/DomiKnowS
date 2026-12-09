"""Extract anonymous pointer geometry from Panda scenes and physical asset sites."""

import math

import numpy as np
from PIL import Image, ImageDraw

from .protocol import MAX_ENTITIES

# These are reusable asset-local sites. Task-created world sites are excluded.
SURFACES = frozenset({'top_side', 'top_region', 'cook_region'})
CONTAINERS = frozenset({'contain_region', 'front_contain_region', 'back_contain_region',
                        'left_contain_region', 'right_contain_region'})
DRAWERS = {'top_region': 'top_level', 'middle_region': 'middle_level', 'bottom_region': 'bottom_level'}
ZONE_DISTANCES = (.08, .12, .16, .24, .32, .36, .40)
Z_UP = np.array([0., 0., 1.])


def _physical_sites(asset):
    # The original MJCF describes asset geometry independently of BDDL.
    prefix = asset.naming_prefix
    for site in asset.worldbody.iter('site'):
        name = site.attrib.get('name', '')
        if name.startswith(prefix):
            yield name[len(prefix):], name


def _joint(asset, suffix):
    candidates = [name for name in asset.joints if name.removeprefix(asset.naming_prefix) == suffix]
    if len(candidates) != 1:
        raise ValueError(f'nonunique articulated asset joint {suffix}')
    return candidates[0]


def _supported_sites(name, asset):
    is_cabinet = 'cabinet' in name
    for role, site in sorted(_physical_sites(asset)):
        entry = {'asset': name, 'site': site, 'part': role}
        if is_cabinet and role in DRAWERS:
            yield {**entry, 'kind': 'drawer', 'joint': _joint(asset, DRAWERS[role])}
        elif role == 'heating_region' and 'microwave' in name:
            if len(asset.joints) != 1:
                raise ValueError('microwave joint binding is ambiguous')
            yield {**entry, 'kind': 'microwave', 'joint': asset.joints[0]}
        elif role in SURFACES:
            yield {**entry, 'kind': 'surface'}
        elif role in CONTAINERS:
            yield {**entry, 'kind': 'compartment'}
    if 'stove' in name and any(j.endswith('_button') for j in asset.joints):
        yield {'asset': name, 'part': 'control', 'kind': 'control', 'joint': _joint(asset, 'button')}


class Scene:
    """Simulator-only geometry; the executor receives this and predicted IDs."""

    def __init__(self, env):
        self.env = env
        self.model, self.data = env.sim.model, env.sim.data
        self.objects = env.env.objects_dict
        self.assets = {**self.objects, **env.env.fixtures_dict}

    def position(self, name):
        return np.array(self.data.get_body_xpos(self.assets[name].root_body))

    def rotation(self, name):
        return np.array(self.data.get_body_xmat(self.assets[name].root_body)).reshape(3, 3)

    def joint_position(self, part):
        return float(self.data.get_joint_qpos(part['joint']))

    def power_off(self, part):
        """Measure the native off criterion without calling task goal predicates."""
        limits = self.assets[part['asset']].object_properties.get('articulation', {}).get('default_turnoff_ranges')
        if not limits:
            return None
        value = self.joint_position(part)
        return value < max(limits) if math.isfinite(value) else None

    def joint_geometry(self, part):
        joint = self.model.joint_name2id(part['joint'])
        return (np.array(self.data.xanchor[joint]), np.array(self.data.xaxis[joint]),
                tuple(map(float, self.model.jnt_range[joint])))

    def joint_fraction(self, part):
        _, _, (low, high) = self.joint_geometry(part)
        value = self.joint_position(part)
        # Cabinet slides and microwave hinges open in the negative direction.
        return (value - low) / (high - low) if part['kind'] == 'control' else (value - high) / (low - high)

    def handle_geoms(self, part):
        asset = self.assets[part['asset']]
        joint = self.model.joint_name2id(part['joint'])
        moving_body = self.model.jnt_bodyid[joint]
        candidates = []
        for geom in asset.contact_geoms:
            index = self.model.geom_name2id(geom)
            body = self.model.geom_bodyid[index]
            while body and body != moving_body:
                body = self.model.body_parentid[body]
            if body == moving_body:
                candidates.append(index)
        if not candidates:
            return []
        if part['kind'] == 'drawer':
            coords = self.data.geom_xpos[candidates] @ self.joint_geometry(part)[1]
            candidates = [i for i, depth in zip(candidates, coords) if depth <= min(coords) + .008]
        elif part['kind'] == 'microwave':
            # The longest capsule on the hinged part is the graspable handle.
            capsules = [i for i in candidates if self.model.geom_type[i] == 3]
            candidates = [max(capsules, key=lambda i: self.model.geom_size[i, 1])] if capsules else []
        return [self.model.geom_id2name(i) for i in candidates]

    def handle(self, part):
        candidates = self.handle_geoms(part)
        if candidates and part['kind'] != 'control':
            indices = [self.model.geom_name2id(name) for name in candidates]
            return np.median(self.data.geom_xpos[indices], axis=0)
        anchor, _, _ = self.joint_geometry(part)
        if part['kind'] == 'control':
            joint = self.model.joint_name2id(part['joint'])
            moving_body = self.model.jnt_bodyid[joint]
            # Use the outer tip of the movable switch, maximizing leverage.
            geoms = np.flatnonzero((self.model.geom_bodyid == moving_body) &
                                   (self.model.geom_contype != 0))
            if len(geoms):
                positions = self.data.geom_xpos[geoms]
                return np.array(positions[np.argmax(np.linalg.norm(positions - anchor, axis=1))])
        raise ValueError('visible handle geometry is unavailable')

    def site_box(self, part):
        site = self.model.site_name2id(part['site'])
        center = np.array(self.data.site_xpos[site])
        rotation = np.array(self.data.site_xmat[site]).reshape(3, 3)
        asset_site = self.assets[part['asset']].worldbody.find(f'.//site[@name="{part["site"]}"]')
        half = np.abs(rotation) @ np.fromstring(asset_site.attrib['size'], sep=' ')
        return center, half

    def available(self, part):
        return part['kind'] not in ('drawer', 'microwave') or self.joint_fraction(part) >= .65

    def extent(self, name):
        asset = self.assets[name]
        # Asset radius is a collision-envelope bound, including handles.
        radius = float(asset.horizontal_radius)
        return radius, abs(float(asset.bottom_offset[2])), float(asset.top_offset[2])

    def table(self):
        arena = self.env.env.model.mujoco_arena
        if not hasattr(arena, 'table_full_size'):
            raise ValueError('scene has no physical support table')
        return np.array(self.env.env.workspace_offset), np.asarray(arena.table_full_size)[:2] / 2

    def catalog(self):
        catalog = []
        table, half = self.table()
        for name, asset in sorted(self.assets.items()):
            catalog.append({'kind': 'object' if name in self.objects else 'fixture', 'asset': name})
            catalog.extend(_supported_sites(name, asset))
            if any(key in name for key in ('plate', 'stove', 'microwave')):
                anchor = self.position(name)
                for axis in range(2):
                    for sign in (-1, 1):
                        for distance in ZONE_DISTANCES:
                            point = anchor.copy()
                            point[axis] += sign * distance
                            point[2] = table[2]
                            if np.all(np.abs(point[:2] - table[:2]) < half - .035):
                                catalog.append({'kind': 'zone', 'asset': name, 'axis': axis,
                                                'direction': sign, 'distance': distance})
        if len(catalog) > MAX_ENTITIES:
            raise ValueError(f'scene has {len(catalog)} pointers, above frozen label capacity {MAX_ENTITIES}')
        return catalog

    def point(self, part, *, marker=False):
        kind = part['kind']
        if kind == 'zone':
            # The patch is frozen in world coordinates before execution.
            return np.array(part['position'])
        if kind == 'control' or (marker and kind in ('microwave', 'drawer')):
            return self.handle(part)
        if 'site' in part:
            return self.site_box(part)[0]
        return self.position(part['asset'])

    def freeze_catalog(self, catalog):
        table, _ = self.table()
        result = []
        for part in catalog:
            if part['kind'] == 'zone':
                point = self.position(part['asset'])
                point[part['axis']] += part['direction'] * part['distance']
                point[2] = table[2]
                part = {**part, 'position': point.tolist()}
            result.append(part)
        return result

    def visible_marker(self, point, depth, asset_pixels=None, camera='agentview'):
        height, width = depth.shape
        index = self.model.camera_name2id(camera)
        rotation = np.array(self.data.cam_xmat[index]).reshape(3, 3)
        x, y, z = rotation.T @ (point - self.data.cam_xpos[index])
        distance = -z
        if distance <= 0:
            return None
        focal = height / (2 * math.tan(math.radians(self.model.cam_fovy[index]) / 2))
        u = round(width / 2 + focal * x / distance)
        v = round(height / 2 - focal * y / distance)
        if not (2 <= u < width - 2 and 2 <= v < height - 2):
            return None
        if asset_pixels is not None and asset_pixels[v-2:v+3, u-2:u+3].any():
            return u, v
        scale = self.model.stat.extent
        near, far = scale * self.model.vis.map.znear, scale * self.model.vis.map.zfar
        depth_patch = near / (1 - depth[v-2:v+3, u-2:u+3] * (1 - near / far))
        return (u, v) if abs(distance - float(np.median(depth_patch))) < .065 else None

    def render(self, obs, catalog):
        raw = np.flipud(obs['agentview_image']).copy()
        depth = np.flipud(obs['agentview_depth']).squeeze()
        segments = np.flipud(obs['agentview_segmentation_instance']).squeeze()
        mapping = {name: tag + 1 for tag, name in self.env.segmentation_id_mapping.items()}
        image = Image.fromarray(raw)
        draw = ImageDraw.Draw(image)
        visible, occupied = [], []
        ordered = sorted(enumerate(catalog), key=lambda pair: pair[1]['kind'] == 'zone')
        for index, part in ordered:
            name, kind = part['asset'], part['kind']
            asset_pixels = segments == mapping[name] if name in mapping else None
            if kind in ('object', 'fixture'):
                if asset_pixels is None:
                    continue
                ys, xs = np.where(asset_pixels)
                if len(xs) < 8:
                    continue
                pos = (int(np.median(xs)), int(np.median(ys)))
            else:
                point = self.point(part, marker=True)
                pos = self.visible_marker(point, depth, asset_pixels if kind != 'zone' else None)
                if pos is None and kind in ('compartment', 'surface'):
                    pos = self.visible_marker(point + self.site_box(part)[1][2] * Z_UP, depth, asset_pixels)
                if pos is None:
                    continue
            x, y = pos
            for dx, dy in ((0, 0), (12, -12), (-12, 12), (17, 13), (-17, -13)):
                tx, ty = x + dx, y + dy
                box = (tx-2, ty-1, tx+14, ty+12)
                if (box[0] < 0 or box[1] < 0 or box[2] >= image.width or box[3] >= image.height
                        or any(box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1]
                               for b in occupied)):
                    continue
                draw.line((x, y, tx, ty), fill='white', width=1)
                draw.rectangle(box, fill='white', outline='black')
                draw.text((tx, ty), str(index), fill='black')
                occupied.append(box)
                visible.append(index)
                break
        return Image.fromarray(raw), image, sorted(visible)
