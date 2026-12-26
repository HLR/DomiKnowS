"""Validate a controller-observed lateral step before a native pickup."""

import math


def measured_step(fields, source):
    def point(raw):
        if not raw.startswith("(") or not raw.endswith(")"):
            raise ValueError("Malformed position")
        xyz = tuple(float(x) for x in raw[1:-1].split(","))
        if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
            raise ValueError("Invalid position")
        return xyz

    try:
        tag, _, _, mode, before, after = fields
        if (
            tag != "clearance-step"
            or mode != {"leftstep": "3", "rightstep": "4"}[source]
        ):
            return False
        a, b = point(before), point(after)
        return abs(a[1] - b[1]) < 0.06 and 0.02 < math.dist(a, b) < 0.18
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


TURNS = {"clockwise": "7", "counterturn": "8", "wideturn": "9", "wideclock": "11"}


def turn_samples(data, owner, index, mode=None):
    steps = 20 if mode in ("wideturn", "wideclock") else 10
    parts, _, tracks = data
    found = []
    for key, part in parts.items():
        if part[0] != owner or part[4] != "False":
            continue
        track = tracks.get(key, [])
        pos = next(
            (i for i, sample in enumerate(track) if sample[1] == (index, "PUTBACK")),
            None,
        )
        if pos is None or pos < steps + 1:
            continue
        found.append(
            [
                [frame, *map(float, pose[:3])]
                for frame, _, _, pose in track[pos - steps - 1 : pos + 1]
            ]
        )
    return found[0] if len(found) == 1 else []


def measured_turn(row, proof):
    """Match the actual carried object's ten fixed steps immediately before release."""
    try:
        tag, index, owner, mode, start, end = proof["receipt"]
        if (
            tag != "carry-turn"
            or mode != TURNS[row["source"]]
            or index != str(row["index"])
            or owner != row["subject"].rsplit("_", 1)[1]
        ):
            return False
        grab = proof["grab"]
        if not (
            type(grab) is int
            and 0 <= grab < row["index"]
            and row["events"][grab] == ["grab", [row["subject"]]]
        ):
            return False
        if any(
            row["subject"] in args
            and verb in ("drop", "putback", "putin", "putobjback", "grab")
            for verb, args in row["events"][grab + 1 :]
        ):
            return False

        def xyz(raw):
            if not raw.startswith("(") or not raw.endswith(")"):
                raise ValueError("Invalid pose")
            return [float(x) for x in raw[1:-1].split(",")]

        a, b = xyz(start), xyz(end)
        path = proof["turn"]
        if (
            len(path) != (22 if mode in ("9", "11") else 12)
            or len(a) != 3
            or len(b) != 3
            or not 0.01 < math.dist(a, b) < (0.25 if mode in ("9", "11") else 0.2)
        ):
            return False
        if any(
            len(p) != 4 or type(p[0]) is not int or not all(map(math.isfinite, p))
            for p in path
        ):
            return False
        return (
            math.dist(path[0][1:], a) < 0.002
            and math.dist(path[-1][1:], b) < 0.002
            and all(
                v[0] == u[0] + 1 and math.dist(u[1:], v[1:]) < 0.02
                for u, v in zip(path, path[1:])  # noqa: RUF007 - Unity replay uses Python 3.8
            )
        )
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        return False
