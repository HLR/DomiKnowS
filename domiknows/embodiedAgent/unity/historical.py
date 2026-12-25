"""Replay archived Unity box geometry against observed fixture motion, without fitting."""

import gzip
import json
import re
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

SCENE_SHA = "9b9bb4ac7f64dd62bb2b7c2de50764b69a10ce5f3bac69f3d048d989a4aba990"
SIGNS = np.array(list(product([-0.5, 0.5], repeat=3)))


def matrix(p, q, s):
    x, y, z, w = q / np.linalg.norm(q)
    m = np.eye(4)
    m[:3, :3] = (
        np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        * s
    )
    m[:3, 3] = p
    if not np.isfinite(m).all():
        raise ValueError("Invalid pose")
    return m


def corners(m, c, size):
    return (c + SIGNS * size) @ m[:3, :3].T + m[:3, 3]


def historical_boxes(raw):
    if sha256(raw).hexdigest() != SCENE_SHA:
        raise ValueError("Unexpected historical scene")
    names, transforms, owners, boxes = {}, {}, {}, []
    for block in raw.decode().split("--- !u!")[1:]:

        def field(name, block=block):
            return re.search(r"^  m_" + name + r": (.*)$", block, re.MULTILINE)[1]

        def ref(name):
            return int(re.search(r"fileID: (-?\d+)", field(name))[1])

        def vec(name):
            return np.array(
                [float(v) for v in re.findall(r"[xyzw]: ([-+\deE.]+)", field(name))]
            )

        kind, ident = block.splitlines()[0].split()[:2]
        i = int(ident[1:])
        if kind == "1":
            names[i] = field("Name")
        elif kind == "4" and "  m_LocalRotation:" in block:
            obj = ref("GameObject")
            owners[obj] = i
            transforms[i] = (
                obj,
                ref("Father"),
                matrix(*[vec("Local" + n) for n in ("Position", "Rotation", "Scale")]),
            )
        elif kind == "65" and field("Enabled") == "1" and field("IsTrigger") == "0":
            boxes.append((i, ref("GameObject"), vec("Center"), vec("Size")))
    result = {}
    for i, owner, c, size in boxes:
        node = owners[owner]
        path = []
        world = np.eye(4)
        while node in transforms:
            obj, node, m = transforms[node]
            path.insert(0, names[obj])
            world = m @ world
        if not node and len(path) >= 3:
            result.setdefault(tuple(path[-3:]), []).append((i, world, c, size))
    return result


def vector(t):
    return np.array([float(x) for x in t.strip("()").split(",")])


def compare(trace, boxes, target, index):
    paths, shapes, poses, owners, frames = {}, {}, {}, {}, {}
    current = None
    with gzip.open(trace, "rt") as lines:
        for line in lines:
            tag, *a = line.rstrip().split("\t")
            if tag == "action":
                current = int(a[0])
            elif tag == "live":
                paths[a[0]] = tuple(
                    re.sub(r"#\d+$", "", x) for x in a[1].strip("/").split("/")
                )
            elif tag == "part" and a[1] == str(target) and a[5] == "False":
                owners[a[0]] = a[1]
            elif tag == "shape" and a[5] == "box":
                shapes[a[0]] = vector(a[6]), vector(a[7])
            elif tag == "pose":
                v = np.array(list(map(float, a[1:])))
                poses.setdefault(a[0], matrix(v[:3], v[3:7], v[7:]))
            elif tag == "phase" and current == index and a[1] in owners:
                frames.setdefault(a[1], []).append(matrix(*map(vector, a[-3:])))
    rows = []
    for part in sorted(owners.keys() & shapes.keys() & poses.keys() & paths.keys()):
        matches = boxes.get(paths[part][-3:], [])
        if len(matches) != 1:
            continue
        i, world, c, size = matches[0]
        initial = poses[part]
        model = corners(world, c, size)
        error = float(
            np.linalg.norm(model - corners(initial, *shapes[part]), axis=1).max()
        )
        motion = frames.get(part, [])
        moving = any(np.max(abs(m - initial)) > 1e-4 for m in motion)
        rec = {
            "part": part,
            "path": "/".join(paths[part]),
            "historical_id": i,
            "reset_error_m": error,
            "moving": moving,
            "frames": len(motion),
        }
        if moving:
            local = np.linalg.inv(initial) @ world
            swept = np.vstack([corners(m @ local, c, size) for m in motion])
            rec.update(lower=swept.min(0).tolist(), upper=swept.max(0).tolist())
        rows.append(rec)
    return rows


if __name__ == "__main__":
    import sys

    root, scene, probes = map(Path, sys.argv[1:])
    boxes = historical_boxes(scene.read_bytes())
    for key, case in json.loads(probes.read_text()).items():
        for index, op in case["operations"].items():
            if op["rule"] != "necessary_sweep_clear":
                continue
            for src in op["sources"]:
                if not src["samples"]:
                    continue
                folder = src["source"]
                suffix = (
                    "-op" + index
                    if folder in ("isolated30", "appliance30", "extra")
                    else ""
                )
                path = root / folder / (key + suffix + ".tsv.gz")
                target = int(re.search(r"\((?:\d+\.)?(\d+)\)", op["command"])[1])
                rows = compare(path, boxes, target, src["native_index"])
                print(
                    json.dumps(
                        {
                            "plan": key,
                            "index": int(index),
                            "source": folder,
                            "reset": src["reset"],
                            "audit_sha256": src["audit_sha256"],
                            "scene_sha256": SCENE_SHA,
                            "trace_sha256": sha256(path.read_bytes()).hexdigest(),
                            "parts": rows,
                            "diagnostic_only": True,
                        },
                        allow_nan=False,
                    )
                )
