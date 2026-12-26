"""Narrow-phase self-contact checks on measured fixture meshes (Y up, metres)."""

from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import travel, vector
from .scan import load


def triangle_pairs(a, b, margin=0.001):
    """Return pairs with no separating axis above margin and proper edge crossings."""
    near = np.ones((len(a), len(b)), dtype=bool)
    for k in range(3):
        near &= a[:, :, k].min(1)[:, None] <= b[:, :, k].max(1) + margin
        near &= a[:, :, k].max(1)[:, None] >= b[:, :, k].min(1) - margin
    i, j = np.nonzero(near)
    if not len(i):
        return 0, 0
    x, y = a[i], b[j]
    ex, ey = (np.roll(t, -1, axis=1) - t for t in (x, y))
    nx, ny = (np.cross(e[:, 0], e[:, 1]) for e in (ex, ey))
    axes = np.concatenate(
        (
            nx[:, None],
            ny[:, None],
            np.cross(ex[:, :, None], ey[:, None, :]).reshape(len(i), 9, 3),
            np.cross(nx[:, None], ex),
            np.cross(ny[:, None], ey),
        ),
        axis=1,
    )
    norm = np.linalg.norm(axes, axis=2)
    axes /= np.where(norm > 1e-14, norm, 1)[:, :, None]
    px, py = (np.einsum("ijk,ilk->ijl", t, axes) for t in (x, y))
    gaps = np.maximum(px.min(1) - py.max(1), py.min(1) - px.max(1)).max(1)
    # Strictly overlapping projections on all nondegenerate SAT axes distinguish
    # crossings from a shared edge, coplanar contact or a small positive gap.
    penetration = np.minimum(px.max(1) - py.min(1), py.max(1) - px.min(1))
    crossing = np.all((penetration > 1e-5) | (norm < 1e-14), axis=1)
    return int(np.sum(gaps <= margin)), int(np.sum(crossing))


def surfaces(base, owner, marker):
    audit = base.with_suffix(".audit").read_bytes()
    path = base.with_suffix(".tsv.gz")
    parts, shapes, samples = load(path)
    meshes = {}
    for line in audit.decode().splitlines():
        if not line.startswith("surface\t"):
            continue
        _, key, name, coords, faces = line.split("\t")
        part = int(key)
        if parts[part][0] != str(owner):
            continue
        if part in meshes or shapes[part][4] != "box":
            raise ValueError("Ambiguous surface binding")
        verts = np.array([vector(s) for s in coords.split(";") if s]) + vector(
            shapes[part][5]
        )
        indices = np.array([int(n) for n in faces.split(",") if n]).reshape(-1, 3)
        if (
            not len(indices)
            or indices.min() < 0
            or indices.max() >= len(verts)
            or not np.isfinite(verts).all()
        ):
            raise ValueError("Invalid fixture mesh")
        meshes[part] = (name, verts[indices])
    owned = {
        j
        for j in samples
        if parts[j][0] == str(owner)
        and parts[j][4] == "False"
        and shapes[j][4] != "empty"
    }
    if set(meshes) != owned or len(owned) != 2:
        raise ValueError("Incomplete housing or lid")
    (lid,) = [j for j in meshes if any(s[1] == marker for s in samples[j])]
    (shell,) = owned - {lid}
    if len(samples[shell]) != 1 or samples[shell][0][2] != "pose":
        raise ValueError("Moving housing")
    moving = [s for s in samples[lid] if s[1] == marker]
    before = [s for s in samples[lid] if s[0] < moving[0][0]]
    if not before or len(moving) < 2:
        raise ValueError("Incomplete sweep")
    track = [before[-1], *moving]

    def world(j, pose):
        return (meshes[j][1] * pose[7:]) @ Rotation.from_quat(
            pose[3:7]
        ).as_matrix().T + pose[:3]

    fixed = world(shell, samples[shell][0][3])
    radius = np.linalg.norm(meshes[lid][1] * track[0][3][7:], axis=-1).max()
    result = []
    prev = track[0][3]
    for frame, _, state, pose in track:
        if state != "pose" or not np.allclose(pose[7:], prev[7:], rtol=0, atol=1e-5):
            raise ValueError("Inconsistent lid transform")
        step = float(travel(prev, pose, radius))
        near, crossed = triangle_pairs(world(lid, pose), fixed, 0.001 + step)
        result.append([frame, near, crossed])
        prev = pose
    return {
        "owner": owner,
        "marker": marker,
        "trace": sha256(path.read_bytes()).hexdigest(),
        "audit": sha256(audit).hexdigest(),
        "parts": {j: [name, len(t)] for j, (name, t) in meshes.items()},
        "samples": result,
        "crossing_frames": sum(x[2] > 0 for x in result),
        "clearance_bounded": not any(x[1] for x in result),
    }
