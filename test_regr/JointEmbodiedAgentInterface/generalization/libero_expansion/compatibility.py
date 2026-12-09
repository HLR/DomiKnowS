"""Build conservative pair observations from frozen simulator geometry."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'generalization.libero_expansion'

if __package__.startswith('generalization.'):
    from transfer.protocol import freeze, indexed, read, sha
else:
    from ...transfer.protocol import freeze, indexed, read, sha
from ..libero_campaign import reset_episode
from .campaign import environment, simulator_versions, verify_file
from .protocol import suite_rows
from .scene import Scene


CLEARANCE = .002
PROTOCOL = 'libero-frozen-placement-witness-v1'


def placement_witness(center, axes, footprint, radius, height, obstacles, *, ceiling=None):
    """Find an upright footprint and unobstructed local entry prism in an axis-aligned envelope."""
    slack = np.asarray(footprint) - radius - CLEARANCE
    if np.any(slack < 0) or (ceiling is not None and ceiling < height + CLEARANCE):
        return None
    for first, second in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                          (-1, -1), (-1, 1), (1, -1), (1, 1)):
        point = center + axes @ (slack * [.75 * first, .75 * second])
        # Leave a small settling gap. Require clearance through an object-height
        # entry prism, independently of arm trajectory or grasp feasibility.
        low = point + [-radius - CLEARANCE, -radius - CLEARANCE, CLEARANCE]
        high = point + [radius + CLEARANCE, radius + CLEARANCE, 2 * height + CLEARANCE]
        if all(np.any(high <= other_low) or np.any(low >= other_high) for other_low, other_high in obstacles):
            return point.tolist()
    return None


def collision_boxes(scene):
    """Outer bounds of physical asset collision shapes in the restored pose."""
    model, data = scene.model, scene.data
    for name, asset in scene.assets.items():
        for geom in asset.contact_geoms:
            i = model.geom_name2id(geom)
            if not (model.geom_contype[i] or model.geom_conaffinity[i]):
                continue
            center = np.asarray(data.geom_xpos[i])
            rotation = np.asarray(data.geom_xmat[i]).reshape(3, 3)
            size = np.asarray(model.geom_size[i])
            kind = model.geom_type[i]
            if kind == 7:  # MuJoCo mesh in its compiled local geometry frame.
                mesh = model.geom_dataid[i]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                points = model.mesh_vert[start:start + count] @ rotation.T + center
                yield name, points.min(axis=0), points.max(axis=0)
                continue
            if kind == 2:  # sphere
                half = np.full(3, size[0])
            elif kind == 3:  # capsule
                half = size[0] + np.abs(rotation[:, 2]) * size[1]
            elif kind == 5:  # cylinder
                half = np.abs(rotation) @ [size[0], size[0], size[1]]
            elif kind in (4, 6):  # ellipsoid and box
                half = np.abs(rotation) @ size
            else:
                half = np.full(3, model.geom_rbound[i])
                if not np.all(half > 0):
                    raise ValueError(f'unsupported unbounded asset collider {geom}')
            yield name, center - half, center + half


def support_region(scene, part):
    kind = part['kind']
    if kind == 'zone':
        table, half = scene.table()
        center = scene.point(part).copy()
        center[2] = table[2]
        # A zone is a fixed point. Its usable footprint comes from the table.
        usable = half - np.abs(center[:2] - table[:2])
        return center, np.zeros((3, 2)), usable, None
    if kind not in ('surface', 'compartment', 'drawer') or not scene.available(part):
        return None
    site = scene.model.site_name2id(part['site'])
    axes = np.asarray(scene.data.site_xmat[site]).reshape(3, 3)
    if not np.allclose(axes[:, 2], [0., 0., 1.], atol=1e-5):
        return None
    center = np.asarray(scene.data.site_xpos[site]).copy()
    size = np.asarray(scene.model.site_size[site])
    inside = kind in ('compartment', 'drawer')
    center[2] += (-size[2] if inside else .025 if part.get('part') == 'cook_region' else size[2])
    return center, axes[:, :2], size[:2], 2 * size[2] if inside else None


def observations(scene, catalog):
    objects = {i: part['asset'] for i, part in enumerate(catalog) if part['kind'] == 'object'}
    by_asset = {asset: pointer for pointer, asset in objects.items()}
    boxes = list(collision_boxes(scene))
    facts, owners, witnesses = [], [], []
    for destination, part in enumerate(catalog):
        if part['kind'] in ('fixture', 'control'):
            continue
        owner = by_asset.get(part['asset']) if part['kind'] != 'zone' else None
        if owner is not None:
            owners.append([destination, owner])
        region = support_region(scene, part)
        for subject, name in objects.items():
            if subject == owner:
                allowed, witness = False, 'same moving asset'
            elif region is not None:
                center, axes, footprint, ceiling = region
                radius, bottom, top = scene.extent(name)
                if not np.isfinite([radius, bottom, top]).all() or radius <= 0 or bottom + top <= 0:
                    continue
                movable_obstacles = [(low, high) for asset, low, high in boxes if asset != name]
                witness = placement_witness(center, axes, footprint, radius, bottom + top,
                                            movable_obstacles, ceiling=ceiling)
                if witness is None:
                    continue
                allowed = True
            else:
                continue
            facts.append({'subject': subject, 'destination': destination, 'allowed': allowed})
            witnesses.append({'subject': subject, 'destination': destination, 'witness': witness})
    return {'executor_compatibility': facts, 'compatibility_destination_owners': owners,
            'frozen_compatibility_geometry': True, 'witnesses': witnesses}


def read_evidence(path, manifest):
    if path is None:
        return {}
    archive = read(path)
    if archive['protocol'] != PROTOCOL or archive['manifest_sha256'] != sha(manifest):
        raise ValueError('pair evidence belongs to a different frozen manifest')
    return indexed(archive['episodes'], (row['episode_id'] for row in suite_rows(read(manifest), 'evaluation')))


def evidence_context(records, episode):
    row = records.get(episode, {})
    return {key: row[key] for key in ('executor_compatibility', 'compatibility_destination_owners',
                                      'frozen_compatibility_geometry') if key in row}


def measure(manifest_path):
    manifest = read(manifest_path)
    if manifest['simulator'] != simulator_versions():
        raise ValueError('geometry extraction requires the pinned simulation runtime')
    rows, current = [], None
    with ExitStack() as stack:
        for row in suite_rows(manifest, 'evaluation'):
            if sha(row['bddl']) != row['source_bddl_sha256']:
                raise ValueError('frozen simulator model changed')
            if current != row['bddl']:
                stack.close()
                env = environment(row['bddl'], render=False)
                stack.callback(env.close)
                current = row['bddl']
            verify_file(row, 'state')
            reset_episode(env, row)
            catalog = read(verify_file(row, 'geometry'))
            result = observations(Scene(env), catalog)
            rows.append({'episode_id': row['episode_id'], **result})
            print(row['episode_id'], len(result['executor_compatibility']), flush=True)
    return {'protocol': PROTOCOL, 'manifest_sha256': sha(manifest_path),
            'source_sha256': sha(Path(__file__)), 'episodes': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    freeze(args.output, measure(args.manifest))
