"""Cross-check measured Unity action markers, collider rotations and overlap partners."""

import gzip
import json
import math
from pathlib import Path


def check(root, plan, record):
    native = record["motion"]
    marker = native["index"], native["marker"]
    movers = {str(r["part"]) for r in native["tracks"]}
    parts, initial, angles, hits = {}, {}, {}, {}
    current = None
    found = False
    with gzip.open(root / record["trace"], "rt") as lines:
        for line in lines:
            tag, *a = line.strip().split("\t")
            if tag == "action":
                current = int(a[0]), a[1]
                found |= current == marker
            elif tag == "part":
                parts[a[0]] = a[1:3]
            elif tag == "pose" and a[0] in movers:
                q = list(map(float, a[4:8]))
                if current != marker:
                    initial[a[0]] = q
                elif a[0] in initial:
                    cosine = abs(sum(x * y for x, y in zip(initial[a[0]], q)))
                    angle = math.degrees(2 * math.acos(min(1.0, cosine)))
                    angles[a[0]] = max(angle, angles.get(a[0], 0.0))
            elif tag == "overlap" and current == marker:
                for x, y in (a[:2], a[:2][::-1]):
                    if x in movers and parts[x][0] != parts[y][0]:
                        hits[parts[y][1]] = max(hits.get(parts[y][1], 0.0), float(a[2]))
    if not found:
        raise ValueError("Missing native action")
    return {
        "plan": plan,
        "index": record["index"],
        "native_index": marker[0],
        "command": record["command"],
        "physical": native["command"],
        "angle_deg": max(angles.values(), default=None),
        "external_overlap_m": hits,
        "diagnostic_only": True,
    }


if __name__ == "__main__":
    import sys

    for line in Path(sys.argv[2]).read_text().splitlines():
        task = json.loads(line)
        for record in task["records"]:
            print(json.dumps(check(Path(sys.argv[1]), task["plan"], record)))
