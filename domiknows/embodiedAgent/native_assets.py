"""Offline MuJoCo asset measurements. Run in the pinned VLABench environment.

Only public input components enter this collector. It never opens a reference
plan, task conditions, or a simulator reward. No simulator imports at runtime.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def button_probe():
    """Drop a calibrated 50 g probe on an unmodified native touch sensor."""
    from dm_control import mjcf
    from VLABench.tasks.components.specific_entities.button import Button
    import numpy as np
    button = Button(name="button")
    model = mjcf.RootElement()
    model.attach(button.mjcf_model)
    probe = model.worldbody.add("body", pos=[0, 0, .034])
    probe.add("freejoint")
    probe.add("geom", type="sphere", size=[.01], mass=.05)
    physics = mjcf.Physics.from_mjcf_model(model)
    physics.forward()
    button._num_activated_steps = 0
    trace = []
    for _ in range(120):
        physics.step()
        button.after_substep(physics, None)
        trace.append(float(physics.bind(button.touch_sensor).sensordata[0]))
    assert np.isfinite(trace).all() and trace[0] == 0 and button.is_pressed()
    return dict(range_N=[button._min_force, button._max_force],
                forces_N=trace, active_steps=int(button.num_activated_steps))


def measure(path):
    """Collision envelope in model coordinates, excluding visual-only meshes."""
    import mujoco as mj
    import numpy as np
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    solids = []
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        center = data.geom_xpos[i]
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[i]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
            points = vertices @ data.geom_xmat[i].reshape(3, 3).T + center
        else:
            from itertools import product
            points = center + np.array(list(product((-1, 1), repeat=3))) * model.geom_rbound[i]
        solids.append(points)
    if not solids:
        raise ValueError("no collision geometry")
    points = np.vstack(solids)
    sites = {model.site(i).name: data.site_xpos[i].tolist() for i in range(model.nsite)
             if model.site(i).name in {"horizontal_radius_site", "top_site", "bottom_site"}}
    result = dict(radius=float(np.linalg.norm(points, axis=1).max()),
                  xml_sha256=sha256(path.read_bytes()).hexdigest(), sites=sites)
    if "vases" in path.parts:
        # A separating axis for each convex collision piece gives a lower
        # bound on the free central cylinder over the upper half of the vase.
        z = points[:, 2].max()
        depth = float(np.ptp(points[:, 2]) / 2)
        theta = np.arange(256) * (2 * np.pi / 256)
        directions = np.stack((np.cos(theta), np.sin(theta)))
        result["cavity_radius"] = float(min((p[:, :2] @ directions).min(axis=0).max()
                                            for p in solids if p[:, 2].max() >= z-depth))
        result["depth"] = depth
    if "flowers" in path.parts:
        # Try both ends of each principal model axis. Include every piece
        # intersecting the insertion slab, even if it straddles the rim.
        stems = []
        for axis in range(3):
            for sign in (-1, 1):
                start = (points[:, axis] * sign).min()
                for depth in (.05, .08, .1):
                    if np.ptp(points[:, axis]) < 2 * depth:
                        continue
                    section = np.vstack([p for p in solids if (p[:,axis]*sign).min() <= start+depth+.002])
                    cross = np.delete(section, axis, axis=1)
                    center = (cross.min(axis=0)+cross.max(axis=0))/2
                    stems.append([depth, float(np.linalg.norm(cross-center, axis=1).max()),
                                  axis, sign, center.tolist()])
        result["stems"] = stems
    return result


def component_key(components):
    return sha256(json.dumps(components, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def probe_panel(components):
    """Test all buttons in the saved pose. No selection, reward or answer input."""
    from dm_control import mjcf
    from VLABench.tasks.components.specific_entities.button import Button
    import numpy as np
    # This isolated touch probe only tests the actuator. A mirror is a
    # passive stimulus and its reflectance must be observed separately.
    if not components or any(c["class"] not in {"Button", "Table", "RandomGeom", "Mirrors"} for c in components):
        return {}
    model = mjcf.RootElement()
    buttons = {}
    for c in components:
        if c["class"] != "Button":
            continue
        if c.get("xml_path") or set(c) - {"name", "class", "position", "orientation", "xml_path"}:
            return {}
        button = Button(name=c["name"])
        frame = model.attach(button.mjcf_model)
        frame.pos, frame.quat = c["position"], c["orientation"]
        button._num_activated_steps = 0
        buttons[c["name"]] = button
        probe = model.worldbody.add("body", pos=np.array(frame.pos) + [0, 0, .034])
        probe.add("freejoint")
        probe.add("geom", type="sphere", size=[.01], mass=.05)
    if not buttons:
        return {}
    physics = mjcf.Physics.from_mjcf_model(model)
    traces = {name: [] for name in buttons}
    for _ in range(120):
        physics.step()
        for name, button in buttons.items():
            button.after_substep(physics, None)
            traces[name].append(float(physics.bind(button.touch_sensor).sensordata[0]))
    result = {}
    for name, button in buttons.items():
        values = traces[name]
        if button.is_pressed() and values[0] == 0 and np.isfinite(values).all():
            result[name] = [int(button.num_activated_steps), min(values[-11:]), max(values[-11:])]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("planning", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panels = {}
    paths = set()
    for path in args.planning.glob("*/*/*/env_config/**/*.json"):
        task = path.parents[2].name
        if task.endswith("_qa"):
            raw = json.loads(path.read_text())
            components = raw.get("task", raw).get("components", ())
            observations = probe_panel(components)
            if observations:
                panels[component_key(components)] = observations
        if not task.startswith(("select_fruit", "insert_flower", "insert_bloom_flower", "select_billiards")):
            continue
        raw = json.loads(path.read_text())
        paths.update(c["xml_path"] for c in raw.get("task", raw).get("components", ()) if c.get("xml_path"))
    print("qualified panels", len(panels))
    result = {"button": button_probe(), "panels": panels, "assets": {}}
    for key in sorted(paths):
        path = (args.assets / key).resolve()
        if not path.is_relative_to(args.assets.resolve()):
            raise ValueError(key)
        try:
            result["assets"][key] = measure(path)
        except (ValueError, OSError) as exc:
            print(key, str(exc)[:160])
    print("measured", len(result["assets"]), "of", len(paths))
    args.output.write_text(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
