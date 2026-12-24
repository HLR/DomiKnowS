"""Audit physical evidence separately from authorization for original VirtualHome scenes."""

import csv
import gzip
import json
import math
import re
from hashlib import sha256
from pathlib import Path


def fingerprint(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def vector(value):
    xyz = tuple(map(float, value.strip("()").split(",")))
    if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
        raise ValueError("Invalid probe coordinates")
    return xyz


def room_separation(box, lower, upper):
    """Distance to a room box. Room membership alone cannot bound the omitted mesh."""
    if not box:
        return None
    center, size = box["center"], box["size"]
    if any(len(x) != 3 for x in (lower, upper, center, size)) or any(
        not all(map(math.isfinite, t)) or t[0] > t[1] or t[3] <= 0
        for t in zip(lower, upper, center, size)
    ):
        raise ValueError("Invalid room or fixture")
    return math.sqrt(
        sum(
            max(0.0, lo - c - s / 2, c - s / 2 - hi) ** 2
            for lo, hi, c, s in zip(lower, upper, center, size)
        )
    )


def observe(lines, index):
    boxes = set()
    samples = set()
    contacts = 0
    bounds = []
    parts = []
    for line in lines:
        fields = line.split("\t")
        if fields[0] not in ("physical-part", "skin-box") or int(fields[1]) != index:
            continue
        if fields[0] == "physical-part":
            parts.append(fields[2:])
            continue
        _, _, tick, frame, box, skin, n, low, high = fields
        key = tick, frame, box, skin
        if key in samples or int(n) < 0:
            raise ValueError("Invalid triangle sample")
        samples.add(key)
        boxes.add(box)
        contacts += int(n) > 0
        bounds.append((vector(low), vector(high)))
    result = {
        "samples": len(samples),
        "boxes": len(boxes),
        "contact_samples": contacts,
        "physical_parts": parts,
        "diagnostic_only": True,
    }
    if bounds:
        result["lower"] = [min(a[i] for a, b in bounds) for i in range(3)]
        result["upper"] = [max(b[i] for a, b in bounds) for i in range(3)]
    return result


def omissions(original, observed, sweep, target):
    actual = {n["id"]: n for n in observed["nodes"]}
    result = []
    for node in original["nodes"]:
        i = node["id"]
        if i in actual:
            continue
        containers = [
            e["to_id"]
            for e in original["edges"]
            if e["from_id"] == i and e["relation_type"] == "INSIDE"
        ]
        rooms = [j for j in containers if actual.get(j, {}).get("category") == "Rooms"]
        gap = None
        if len(rooms) == 1 and sweep["samples"]:
            gap = room_separation(
                actual[rooms[0]].get("bounding_box"), sweep["lower"], sweep["upper"]
            )
        result.append(
            {
                "id": i,
                "name": node["class_name"],
                "inside_target": target in containers,
                "rooms": rooms,
                "room_gap_m": gap,
                "extent_verified": False,
            }
        )
    return result


def audit(root, reference, plans):
    output = {}
    for row in reference:
        if row.get("pending") != "True":
            continue
        plan, i = row["plan"], int(row["index"])
        if plans[plan][i] != row["command"]:
            raise ValueError("Reference mismatch")
        original = json.loads((root / "inputs" / (plan + ".json")).read_text())
        record = output.setdefault(
            plan,
            {"graph": fingerprint(original), "operations": {}, "diagnostic_only": True},
        )
        if str(i) in record["operations"]:
            raise ValueError("Duplicate reference")
        ids = [int(x) for x in re.findall(r"\((?:\d+\.)?(\d+)\)", row["command"])]
        sources = []
        for directory in (
            "reconstructed30",
            "reconstructed30/prefix",
            "bounded30",
            "isolated30",
            "appliance30",
            "extra",
        ):
            suffix = (
                "-op" + str(i)
                if directory in ("isolated30", "appliance30", "extra")
                else ""
            )
            base = root / directory / (plan + suffix)
            if not base.with_suffix(".graph.gz").is_file():
                continue
            with gzip.open(base.with_suffix(".graph.gz")) as f:
                reset = json.load(f)
            binding = json.loads(base.with_suffix(".repair.json").read_text())
            if binding.get("diagnostic_only") is not True:
                raise ValueError("Missing provenance")
            indices = binding["indices"]
            if i >= len(indices):
                continue
            path = base.with_suffix(".audit")
            raw = path.read_bytes() if path.exists() else b""
            sweep = observe(raw.decode().splitlines(), indices[i])
            nodes = {n["id"]: n for n in reset["nodes"]}
            sweep.update(
                source=directory,
                reset=fingerprint(reset),
                audit_sha256=sha256(raw).hexdigest(),
                native_index=indices[i],
                observed=[nodes.get(j, {}).get("class_name") for j in ids],
            )
            if row["rule"] == "necessary_sweep_clear":
                sweep["omissions"] = omissions(original, reset, sweep, ids[0])
            sources.append(sweep)
        record["operations"][str(i)] = {
            "command": row["command"],
            "rule": row["rule"],
            "sources": sources,
        }
    return output


if __name__ == "__main__":
    import sys

    with open(sys.argv[2], encoding="utf-8-sig") as src:
        print(
            json.dumps(
                audit(
                    Path(sys.argv[1]),
                    csv.DictReader(src),
                    json.loads(Path(sys.argv[3]).read_text()),
                ),
                allow_nan=False,
            )
        )
