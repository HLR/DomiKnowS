"""Calibrated sealed bottle on a wetted surface, distinct from dispensing."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import release_trial, vector

MODEL = "sealed-upright-virtual-bottle-v1"


def article(pair, action, events, subject):
    if pair != ("dish_soap", "sink") or action != "putback":
        return False
    return not any(
        verb in {"open", "pour", "squeeze", "drink", "empty", "fill"}
        and subject in args
        for verb, args in events
    )


def dimensions(fields, pose):
    if fields[1] != "DishWashingLiquid_1" or fields[4] != "box":
        return None
    scale = np.array(pose[7:])
    half = abs(scale) * vector(fields[6]) / 2
    if not (
        0.14 <= half[1] <= 0.16
        and min(half[0], half[2]) > 0.01
        and max(half[0], half[2]) < 0.10
    ):
        return None
    return vector(fields[5]) * scale, half


def release(p, dims, pose, support, mass, mu, bounds, drift, slots):
    # The anchor used for the Unity grab is offset from the solid. Vary
    # the center of mass independently while retaining the collision box.
    offset, half = dims
    rot = Rotation.from_quat(pose[3:7])
    if rot.as_matrix()[1, 1] < 0.999:
        return False
    nominal = None
    for fraction in (0, -0.3, 0.3):
        bias = np.array([0, fraction * half[1], 0])
        shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half.tolist(),
            collisionFramePosition=(-bias).tolist(),
        )
        center = pose[:3] + rot.apply(offset + bias)
        settled = []
        if not release_trial(
            p,
            shape,
            [*center, *pose[3:7]],
            support,
            mass,
            mu,
            bounds=bounds,
            drift=drift,
            settled=settled,
        ):
            return False
        state = settled[0]
        xyz, q = state["pose"]
        after = Rotation.from_quat(q)
        if after.as_matrix()[1, 1] < 0.999:
            return False
        state["pose"] = [(xyz - after.apply(offset + bias)).tolist(), q]
        if nominal is None:
            nominal = state
        if np.max(abs(np.subtract(nominal["bounds"], state["bounds"]))) > 0.002:
            return False
    slots.append(nominal)
    return True


def verified(row, result):
    if not article(("dish_soap", "sink"), row["action"], row["events"], row["subject"]):
        return False
    if (
        result.get("bottle_model") != MODEL
        or result.get("mass_trials") != 27
        or result.get("support_part") != "Sink"
    ):
        return False
    if not result.get("welded_grid") or len(set(result.get("walls", []))) != 4:
        return False
    slot = result["slot"]
    box = np.asarray(slot["bounds"])
    return (
        box.shape == (2, 3)
        and 0.28 <= box[1, 1] - box[0, 1] <= 0.32
        and Rotation.from_quat(slot["pose"][1]).as_matrix()[1, 1] >= 0.999
    )
