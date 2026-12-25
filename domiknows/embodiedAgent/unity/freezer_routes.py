"""Candidate routes for a partially occupied freezer in Unity coordinates."""

import numpy as np


def extra_offsets(occupied, remaining):
    """Bias late loads toward the middle and leave room for the last grasp."""
    if occupied and remaining == 1:
        for x in (-.20, -.15, -.10, 0, .10, .15, .20):
            for z in (.22, .32, .4, .12, 0, -.2):
                yield x, z
    for x in (-.48, .48, -.3, .3, -.15, .15, 0):
        for z in (-.48, .48, -.28, .28, 0):
            yield x, z


def raised_routes(init, end, target, low, high, lower, upper):
    """Enter above existing loads, traverse inside, then lower vertically.

    The mesh pivot can be off center. Place the collision box relative to
    the shelf edge. The caller tests every segment and the final release.
    """
    offset = end[:3] - (lower + upper) / 2
    half = (upper - lower) / 2
    near = np.array(init, dtype=float)
    near[2] = low[2] - 1.18
    for lift in (.175, .225, .125):
        above = target.copy()
        above[1] += lift
        if above[1] - offset[1] + half[1] >= high[1]:
            continue
        for inset in (.18, .205, .235, .265):
            for x in (low[0] + inset, high[0] - inset):
                center = np.array([x, above[1] - offset[1], low[2] + max(.18, half[2] + .005)])
                if np.any(center - half < low) or np.any(center + half > high):
                    continue
                entry = above.copy()
                entry[0] = x + end[0] - (lower[0] + upper[0]) / 2
                entry[2] = center[2] + end[2] - (lower[2] + upper[2]) / 2
                far = entry.copy()
                far[2] = near[2]
                yield [init, near, far, entry, above, target]
