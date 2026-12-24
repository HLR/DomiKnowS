"""Generate symbolic fit bounds from native MuJoCo assets, without reference plans.

Run with the VLABench assets directory and an existing catalog (path and kind
inventory) or a JSON mapping of relative XML paths to native component classes.
No simulator or mesh dependency is needed when consuming the resulting catalog.
"""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull


def stem_bound(pieces):
    """Enclose every convex collision piece crossing the first 52 mm of a stem."""
    points = np.vstack(pieces)
    axes = list(np.eye(3))
    axes.append(np.linalg.eigh(np.cov(points.T))[1][:, -1])
    best = None
    for axis in axes:
        for u in (axis, -axis):
            start = (points @ u).min()
            if np.ptp(points @ u) < .1:
                continue
            edge = start + .052
            section = []
            for part in pieces:
                z = part @ u
                if z.min() > edge:
                    continue
                section.extend(part[z <= edge])
                if z.max() <= edge:
                    continue
                # A cut through a convex body adds vertices on its edges.
                for face in ConvexHull(part).simplices:
                    for i, j in itertools.combinations(face, 2):
                        if (z[i] < edge < z[j]) or (z[j] < edge < z[i]):
                            section.append(part[i]+(part[j]-part[i])*(edge-z[i])/(z[j]-z[i]))
            if not section:
                continue
            cross = np.asarray(section)
            cross = cross - np.outer(cross @ u, u)
            center = (cross.min(axis=0)+cross.max(axis=0))/2
            center -= u * (center @ u)
            radius = np.linalg.norm(cross-center, axis=1).max()
            radial = np.linalg.norm(points-np.outer(points @ u, u)-center, axis=1).max()
            if best is None or radius < best[0]:
                best = [float(radius), float(radial), u.tolist(), center.tolist()]
    return best


def refine_stem(pieces, initial):
    """Search stem tilts and offsets while bounding the complete cut section."""
    from scipy.optimize import differential_evolution
    points = np.vstack(pieces)
    edges = []
    for part in pieces:
        faces = ConvexHull(part).simplices
        pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        edges.extend(part[np.unique(np.sort(pairs, axis=1), axis=0)])
    a, b = np.asarray(edges).transpose(1, 0, 2)
    axis = np.asarray(initial[2])
    basis = np.linalg.svd(axis.reshape(1, 3))[2][1:]
    tip = points[np.argmin(points @ axis)]

    def candidate(parameters, report=False):
        direction = axis + parameters[:2] @ basis
        direction /= np.linalg.norm(direction)
        edge = (points @ direction).min() + .052
        left, right = a @ direction - edge, b @ direction - edge
        mask = (left < 0) != (right < 0)
        cut = a[mask] + (b[mask]-a[mask]) * (left[mask]/(left[mask]-right[mask]))[:, None]
        section = np.vstack((points[points @ direction <= edge], cut))
        center = tip + parameters[2:] @ basis
        center -= (center @ direction) * direction

        def radius(p):
            return float(np.linalg.norm(p-np.outer(p @ direction, direction)-center, axis=1).max())
        r = radius(section)
        return [r, radius(points), direction.tolist(), center.tolist()] if report else r

    search = differential_evolution(candidate, [(-.55, .55)]*2 + [(-.04, .04)]*2,
                                    seed=0, maxiter=65, popsize=8)
    return min(initial, candidate(search.x, True), key=lambda x: x[0])


def sphere_envelope():
    """Vertices of a circumscribed polyhedron from tangent planes."""
    from scipy.spatial import HalfspaceIntersection
    normals = np.array(list(itertools.product(range(-2, 3), repeat=3)), dtype=float)
    normals = normals[np.max(np.abs(normals), axis=1) == 2]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return HalfspaceIntersection(np.column_stack((normals, -np.ones(len(normals)))), np.zeros(3)).intersections


def rotated_box(points):
    """Find a narrow projection for insertion, retaining the actual rotation."""
    from scipy.optimize import differential_evolution
    from scipy.spatial.transform import Rotation
    hull = points[ConvexHull(points).vertices]

    def measure(angles):
        axes = Rotation.from_euler("xyz", angles).as_matrix()
        return np.ptp(hull @ axes, axis=0), axes

    def width(angles):
        x, y, z = measure(angles)[0]
        # Prefer narrow footprints without increasing the required box depth.
        return max(x, y, z * .178 / .316)

    result = differential_evolution(width, [(-np.pi, np.pi)]*3, seed=0, tol=1e-5)
    size, axes = measure(result.x)
    return dict(size=size.tolist(), axes=axes.tolist())


def flower_sections(pieces, stem):
    """Enclose the inserted flower by part in its stem-aligned frame."""
    axis, center = np.asarray(stem[2]), np.asarray(stem[3])
    basis = np.linalg.svd(axis.reshape(1, 3))[2][1:]
    tip = min((p @ axis).min() for p in pieces)
    result = []
    for part in pieces:
        local = np.column_stack(((part-center) @ basis.T, part @ axis-tip))
        result.append([local.min(axis=0).tolist(), local.max(axis=0).tolist()])
    return result


def collision_pieces(path):
    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    pieces = []
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[i]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
        elif model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            vertices = corners*model.geom_size[i]
        elif model.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE and "flowers" in path.parts:
            vertices = sphere_envelope()*model.geom_size[i, 0]
        else:
            vertices = corners*model.geom_rbound[i]
        pieces.append(vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    # These two classes add collision geoms in mul_texture_entities.py.
    if path.name in ("billiards.xml", "nametag.xml"):
        mesh = model.mesh("ball_col" if path.name == "billiards.xml" else "tag").id
        first = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[first:first+model.mesh_vertnum[mesh]]
        radius = float(np.linalg.norm(verts, axis=1).max()+np.linalg.norm(model.mesh_pos[mesh]))
        pieces = [corners*radius]
    if path.name == "poker_asset.xml":
        import xml.etree.ElementTree as ET
        geom = ET.parse(path).find(".//default[@class='collision']/geom")
        assert geom.get("type") == "box"
        pieces = [corners*np.fromstring(geom.get("size"), sep=" ")]
    return model, data, pieces


def export_hulls(root, paths, output):
    """Keep the convex vertices of each native collision geom, in metres."""
    import mujoco as mj
    arrays = {"mujoco": np.asarray(mj.__version__)}
    for key in sorted(set(paths)):
        path = (root/key).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix != ".xml":
            raise ValueError(key)
        _, _, pieces = collision_pieces(path)
        hulls = [p[ConvexHull(p).vertices] for p in pieces]
        arrays[key] = np.vstack(hulls)
        arrays[key+":sizes"] = np.array(list(map(len, hulls)))
        arrays[key+":digest"] = np.asarray(hashlib.sha256(path.read_bytes()).hexdigest())
    np.savez_compressed(output, **arrays)


def measure(path):
    import mujoco as mj
    model, data, pieces = collision_pieces(path)
    points = np.vstack(pieces)
    result = dict(bounds=[points.min(axis=0).tolist(), points.max(axis=0).tolist()],
                  xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if path.name == "nail.xml":
        assert model.njnt == 1 and model.jnt_limited[0] and model.jnt_type[0] == mj.mjtJoint.mjJNT_SLIDE
        result["slide"] = (model.jnt_axis[0]*np.ptp(model.jnt_range[0])).tolist()
    if "vases" in path.parts:
        # A separating plane for each convex part crossing the top 52 mm.
        theta = np.arange(512) * (2*np.pi/512)
        directions = np.stack((np.cos(theta), np.sin(theta)))
        from scipy.optimize import linprog
        walls = [p[:, :2] for p in pieces if p[:, 2].max() >= points[:, 2].max()-.052]
        center = np.zeros(2)
        for iteration in range(4):
            offsets = np.array([((wall-center) @ directions).min(axis=0) for wall in walls])
            normals = directions[:, offsets.argmax(axis=1)].T
            distances = offsets.max(axis=1)
            if not iteration:
                result["opening"] = float(min(distances))
            # Each half-plane keeps the cylinder on the interior side of
            # one entire convex wall. Recompute the final clearance below.
            solution = linprog([0, 0, -1], np.column_stack((normals, np.ones(len(walls)))),
                               distances+normals @ center, bounds=[(-.008, .008)]*2+[(0, None)])
            if not solution.success:
                break
            center = solution.x[:2]
        radius = min(((wall-center) @ directions).min(axis=0).max() for wall in walls)
        result["throat"] = dict(center=center.tolist(), radius=float(radius))
    if path.name == "counter.xml":
        # Derive a conservative central rectangle on the upper surface.
        top = points[points[:, 2] >= points[:, 2].max()-.02, :2]
        normals = ConvexHull(top).equations
        result["half"] = [float(min(-c/(abs(x)+abs(y)) for x,y,c in normals))]*2
    if path.name == "table.xml":
        base = max(pieces, key=lambda p: np.prod(np.ptp(p[:, :2], axis=0)))
        result["half"] = np.minimum(-base.min(axis=0), base.max(axis=0))[:2].tolist()
    if "flowers" in path.parts:
        result["stem"] = stem_bound(pieces)
        if result["stem"] and result["stem"][0] > .016:
            result["angled_stem"] = refine_stem(pieces, result["stem"])
        for key in ("stem", "angled_stem"):
            if result.get(key):
                result[key+"_parts"] = flower_sections(pieces, result[key])
        result["parts"] = [[p.min(axis=0).tolist(), p.max(axis=0).tolist()] for p in pieces]
    if "toys" in path.parts or "toy" in path.parts:
        result["rotated"] = rotated_box(points)
    if "plates" in path.parts or "placemats" in path.parts:
        sites = data.site_xpos[model.site_group == 3]
        if len(sites) >= 2:
            result["half"] = np.minimum(-sites.min(axis=0), sites.max(axis=0))[:2].tolist()
        for i in range(model.nsite):
            if model.site(i).name == "horizontal_radius_site":
                result["disc"] = float(np.linalg.norm(data.site_xpos[i,:2]))
    if "giftbox" in path.parts or path.name == "billiards_table.xml":
        result["solids"] = [[p.min(axis=0).tolist(), p.max(axis=0).tolist()] for p in pieces]
        if path.name == "billiards_table.xml":
            result["pockets"] = {model.body(i).name: data.xpos[i].tolist()
                                 for i in range(model.nbody) if model.body(i).name.startswith("container_")}
    return result


def generate(root, keys):
    import mujoco as mj
    assets = {}
    for key in sorted(set(keys)):
        path = (root/key).resolve()
        if not path.is_relative_to(root.resolve()) or path.suffix != ".xml":
            raise ValueError(key)
        try:
            assets[key] = dict(measure(path), kind=keys[key])
        except (ValueError, OSError) as exc:
            print(key, str(exc)[:160], file=sys.stderr)
    print(json.dumps(dict(mujoco=mj.__version__, assets=assets), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    manifest = json.loads(Path(sys.argv[2]).read_text())
    if len(sys.argv) == 4:
        export_hulls(Path(sys.argv[1]), manifest, sys.argv[3])
        sys.exit(0)
    if "assets" in manifest:
        manifest = {path: asset["kind"] for path, asset in manifest["assets"].items()}
    generate(Path(sys.argv[1]), manifest)

