"""Read opposing finger contacts without treating a single touch as a grasp."""


def finger_contacts(env, target):
    """Report Franka pad contacts in MuJoCo's world contact frame.

    Normal force is diagnostic. Missing sensors never certify a grasp.
    """
    import numpy as np

    result = dict(left=False, right=False, opposed=False, normal_force=None)
    if target is None:
        return result
    try:
        physics, model = env.physics, env.robot.mjcf_model
        ids = lambda geoms: {int(physics.bind(g).element_id) for g in geoms}
        objects = ids(target.geoms)
        pads = {side: ids(model.find("body", side + "_finger").find_all("geom"))
                for side in ("left", "right")}
        normals = {"left": [], "right": []}
        forces = []
        for i, contact in enumerate(physics.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if a not in objects and b not in objects:
                continue
            pad = b if a in objects else a
            for side, geoms in pads.items():
                if pad not in geoms or float(contact.dist) > 0:
                    continue
                normal = np.asarray(contact.frame).reshape(-1)[:3]
                normals[side].append(normal if a == pad else -normal)
                result[side] = True
                try:
                    import mujoco
                    force = np.zeros(6)
                    mujoco.mj_contactForce(physics.model.ptr, physics.data.ptr, i, force)
                    forces.append(float(force[0]))
                except (ImportError, AttributeError, TypeError, ValueError):
                    pass
        result["opposed"] = any(float(a @ b) < -.3 for a in normals["left"] for b in normals["right"])
        result["normal_force"] = sum(forces) if forces else None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    return result
