"""Conservative clearance for a specified native-state kinematic interpolant."""

from itertools import combinations

import numpy as np


ROUNDING_MARGIN_M = 1e-8


def _rotation_chord(angle):
    """Upper bound on displacement per unit lever across an angular arc."""
    return 2 * np.sin(np.minimum(np.abs(angle), np.pi) / 2)


def _box_gap(c1, r1, h1, c2, r2, h2):
    """A lower bound on separation using world axes and both boxes' axes."""
    delta = c2 - c1
    aabb_gap = np.abs(delta) - np.abs(r1) @ h1 - np.abs(r2) @ h2
    rt1, rt2 = np.swapaxes(r1, -1, -2), np.swapaxes(r2, -1, -2)
    first = np.abs(rt1 @ delta) - h1 - np.abs(rt1 @ r2) @ h2
    second = np.abs(rt2 @ delta) - h2 - np.abs(rt2 @ r1) @ h1
    return np.maximum.reduce(tuple(gap.max(axis=(-1, -2)) for gap in (aabb_gap, first, second)))


class ClearanceModel:
    """Bound each geom's travel by summing its ancestors' maximum displacements."""

    def __init__(self, model):
        import mujoco

        if model.nflex:
            raise ValueError("qualification requires rigid collision geometry")
        self.model = model
        self.data = mujoco.MjData(model)
        self.kinematics = mujoco.mj_kinematics
        # Exact convex distance, the same hull MuJoCo's narrow phase collides.
        self.distance = mujoco.mj_geomDistance
        self.fromto = np.zeros(6)
        self.plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
        self.supported_types = {int(t) for t in (
            mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH,
        )}
        self.hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        self.slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
        self.free = int(mujoco.mjtJoint.mjJNT_FREE)
        self.ball = int(mujoco.mjtJoint.mjJNT_BALL)
        self.parents = model.body_parentid
        self.boxes = model.geom_aabb.reshape(-1, 2, 3)
        self.half = self.boxes[:, 1]
        self.radii = np.linalg.norm(self.boxes[:, 0], axis=1) + np.linalg.norm(self.half, axis=1)
        self.margins = np.asarray(model.geom_margin)
        self.geom_types = np.asarray(model.geom_type)
        self.geom_bodies = np.asarray(model.geom_bodyid)
        self.finite = np.isin(self.geom_types, tuple(self.supported_types))
        self.finite &= np.isfinite(self.boxes).all(axis=(1, 2)) & (self.half >= 0).all(axis=1)

        # Telescoping a chain with one joint per body keeps the reference lever
        # exact. Unsupported joints and mocap ancestors leave clearance unknown.
        chains = []
        for body in self.geom_bodies:
            branch = []
            while body:
                if model.body_mocapid[body] >= 0 or model.body_jntnum[body] > 1:
                    branch = None
                    break
                if model.body_jntnum[body] == 1:
                    branch.append(int(model.body_jntadr[body]))
                body = self.parents[body]
            chains.append(branch)
        self.unsupported = np.array([chain is None for chain in chains])
        self.ancestors = np.zeros((model.ngeom, model.njnt), dtype=bool)
        for geom, chain in enumerate(chains):
            if chain:
                self.ancestors[geom, chain] = True

        explicit = {tuple(sorted((int(i), int(j)))): float(margin)
                    for i, j, margin in zip(model.pair_geom1, model.pair_geom2, model.pair_margin, strict=True)}
        self.collision_pairs = {}
        filter_parent = not bool(int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
        for i, j in combinations(range(model.ngeom), 2):
            if (i, j) in explicit:
                self.collision_pairs[i, j] = max(explicit[i, j], 0.0)
                continue
            first, second = self.geom_bodies[[i, j]]
            a, b = model.body_weldid[[first, second]]
            native_mask = ((model.geom_contype[i] & model.geom_conaffinity[j]) or
                           (model.geom_contype[j] & model.geom_conaffinity[i]))
            if not native_mask or a == b:
                continue
            if filter_parent and a and b and (model.body_weldid[self.parents[a]] == b
                                             or model.body_weldid[self.parents[b]] == a):
                continue
            # Including explicitly excluded body pairs is conservative.
            self.collision_pairs[i, j] = max(self.margins[i], self.margins[j], 0.0)

    def start(self, qpos, mocap_pos, mocap_quat):
        self.start_qpos = np.asarray(qpos).copy()
        self.data.qpos[:] = qpos
        self.data.mocap_pos[:] = mocap_pos
        self.data.mocap_quat[:] = mocap_quat
        self.kinematics(self.model, self.data)

    def _travel(self, end_qpos, geoms):
        translation = np.zeros(self.model.njnt)
        rotation = np.zeros(self.model.njnt)
        for k, (kind, address) in enumerate(zip(self.model.jnt_type, self.model.jnt_qposadr, strict=True)):
            before, after = self.start_qpos[address:], end_qpos[address:]
            if kind == self.slide:
                translation[k] = abs(after[0] - before[0])
            elif kind == self.hinge:
                rotation[k] = _rotation_chord(after[0] - before[0])
            elif kind in (self.ball, self.free):
                offset = 3 if kind == self.free else 0
                if offset:
                    translation[k] = np.linalg.norm(after[:offset] - before[:offset])
                q1, q2 = before[offset:offset + 4], after[offset:offset + 4]
                divisor = np.linalg.norm(q1) * np.linalg.norm(q2)
                rotation[k] = 2 * np.sqrt(max(0, 1 - min(1, abs(float(q1 @ q2)) / divisor)**2)) if divisor else np.inf
            else:
                rotation[k] = np.inf
        lever = (np.linalg.norm(self.data.geom_xpos[geoms, None, :] - self.data.xanchor[None, :, :], axis=2)
                 + self.radii[geoms, None])
        transforms = self.ancestors[geoms]
        terms = np.zeros_like(lever)
        np.multiply(lever, rotation, out=terms, where=transforms)
        travel = terms.sum(axis=1) + np.where(transforms, translation, 0.).sum(axis=1)
        return np.where(self.unsupported[geoms], np.inf, travel)

    def clear_pairs(self, pairs, end_qpos):
        """Return true only for pairs separated throughout the interpolant."""
        pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        result = np.zeros(len(pairs), dtype=bool)
        if not len(pairs) or not np.isfinite(end_qpos).all() or not np.isfinite(self.start_qpos).all():
            return result
        geoms, indices = np.unique(pairs, return_inverse=True)
        first, second = indices.reshape(-1, 2).T
        travel = self._travel(end_qpos, geoms)
        basis = self.data.geom_xmat[geoms].reshape(-1, 3, 3)
        origins = self.data.geom_xpos[geoms]
        centers = origins + (basis @ self.boxes[geoms, 0, :, None]).squeeze(-1)
        half = self.half[geoms, :, None]
        margins = np.array([self.collision_pairs[tuple(pair)] for pair in pairs])
        needed = travel[first] + travel[second] + margins + ROUNDING_MARGIN_M
        both = self.finite[pairs].all(axis=1)
        a, b = first[both], second[both]
        gap = _box_gap(centers[a, :, None], basis[a], half[a], centers[b, :, None], basis[b], half[b])
        result[both] = gap > needed[both]
        for plane, other in ((first, second), (second, first)):
            mask = (self.geom_types[geoms[plane]] == self.plane) & self.finite[geoms[other]] & (travel[plane] == 0)
            normal = basis[plane[mask], :, 2]
            a, b = plane[mask], other[mask]
            gap = (np.sum((centers[b] - origins[a]) * normal, axis=1)
                   - (np.abs(normal[:, None, :] @ basis[b]) @ half[b]).reshape(-1))
            result[mask] = gap > needed[mask]
        # Boxes around meshes overlap for adjacent links that never touch. A
        # static convex distance at the interval start is a tighter gap, and
        # the same travel bound still covers the whole interpolant.
        for index in np.flatnonzero(both & ~result & np.isfinite(needed)):
            a, b = (int(geom) for geom in pairs[index])
            gap = self.distance(self.model, self.data, a, b, float(needed[index]) + 1e-3, self.fromto)
            result[index] = gap > needed[index]
        return result
