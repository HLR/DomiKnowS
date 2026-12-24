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


def measure(path):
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
        result["opening"] = float(min((p[:, :2] @ directions).min(axis=0).max()
                                      for p in pieces if p[:, 2].max() >= points[:, 2].max()-.052))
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
    if "assets" in manifest:
        manifest = {path: asset["kind"] for path, asset in manifest["assets"].items()}
    generate(Path(sys.argv[1]), manifest)

