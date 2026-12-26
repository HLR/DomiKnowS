"""Generate candidate release centers between occupied and reserved volumes."""

import numpy as np


def free_centers(lower, upper, size, obstacles, limit=20):
    """Sample each distinct horizontal gap with the footprint inflated by clearance."""
    axes = [0, 2]
    low = np.asarray(lower)[axes] + size[axes] / 2
    high = np.asarray(upper)[axes] - size[axes] / 2
    if np.any(high <= low):
        return []
    cuts = [{a, b} for a, b in zip(low, high)]
    blocked = []
    for bounds in obstacles:
        a, b = np.asarray(bounds)
        if b[1] < lower[1] or a[1] > lower[1] + size[1] + 0.005:
            continue
        left = np.maximum(low, a[axes] - size[axes] / 2 - 0.003)
        right = np.minimum(high, b[axes] + size[axes] / 2 + 0.003)
        if np.any(left >= right):
            continue
        blocked.append((left, right))
        for k in range(2):
            cuts[k].update((left[k], right[k]))
    gaps = []
    for values in cuts:
        values = sorted(values)
        intervals = np.diff(values)
        gaps.append(
            [
                (values[i] + width / 2, width)
                for i, width in enumerate(intervals)
                if width > 0.001
            ]
        )
    ranked = []
    for x, w in gaps[0]:
        for z, h in gaps[1]:
            if any(a[0] <= x <= b[0] and a[1] <= z <= b[1] for a, b in blocked):
                continue
            center = (np.array([x, z]) - (low + high) / 2) / (high - low)
            ranked.append((min(w, h), w * h, tuple(center.tolist())))
    return [point for _, _, point in sorted(ranked, reverse=True)[:limit]]
