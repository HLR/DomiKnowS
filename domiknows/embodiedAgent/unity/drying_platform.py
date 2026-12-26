"""Detachable simulated drying board seated on the measured tray top."""

import numpy as np

MODEL = "drying-board-340-v1"


def bounds(box):
    a, b = np.asarray(box, dtype=float)
    if a.shape != (3,) or not np.isfinite([a, b]).all() or np.any(b <= a):
        raise ValueError("Invalid tray geometry")
    width, _, depth = b - a
    if not (0.34 <= width <= 0.45 and 0.24 <= depth <= 0.32):
        raise ValueError("Unsupported tray dimensions")
    center = (a + b) / 2
    center[1] = b[1] + 0.006
    half = np.array([0.17, 0.006, 0.17])
    return np.array([center - half, center + half])


def attach(p, floor, fixed, body, owner):
    support, a, b = floor
    board = bounds([a, b])
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.17, 0.006, 0.17])
    handle = p.createMultiBody(0, shape, basePosition=board.mean(axis=0))
    if any(
        p.getClosestPoints(handle, j, 0.002) for j in [*fixed, body] if j != support
    ):
        p.removeBody(handle)
        raise ValueError("Drying board interferes with scene")
    fixed[handle] = MODEL
    return (handle, *board), {
        "receiver": str(owner),
        "base": [a.tolist(), b.tolist()],
        "model": MODEL,
    }


def verified(row, t):
    try:
        board = t["board"]
        return (
            board["receiver"] == row["destination"].rsplit("_", 1)[1]
            and board["model"] == t["support_part"] == MODEL
            and np.allclose(
                bounds(board["base"]), t["slot"]["floor"], rtol=0, atol=1e-6
            )
        )
    except (ValueError, TypeError, KeyError, IndexError):
        return False
