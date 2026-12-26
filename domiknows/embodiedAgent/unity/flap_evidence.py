"""Bind measured Unity envelope motion to its original mail operation."""

import gzip
import json
import math
import re
from hashlib import sha256

from .live_actions import verified_actions
from .session import digest


def vector(raw):
    values = [float(x) for x in raw.strip("()").split(",")]
    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise ValueError("Invalid flap position")
    return values


def certified(row):
    try:
        m = row["measurement"]
        if (
            row["source"] != "envelope"
            or row["rule"] != "necessary_sweep_clear"
            or row["action"] not in ("open", "close")
            or not re.fullmatch("mail_[0-9]+", row["subject"])
            or m["owner"] != row["subject"].split("_")[1]
            or m["verb"] != row["action"].upper()
            or any(
                row[k] != m[k] for k in ("prefix", "index", "trace", "audit", "reset")
            )
            or len(m["steps"]) != 55
        ):
            return False
        state = False
        for action, args in row["events"]:
            if args == [row["subject"]] and action in ("open", "close"):
                state = action == "open"
        if state != (row["action"] == "close"):
            return False
        pivot = None
        last = None
        for tick, record in enumerate(m["steps"], 1):
            t, angle, clear, pad, axis, center = record
            expected = 2 * tick if row["action"] == "open" else 110 - 2 * tick
            if (
                t != tick
                or not all(map(math.isfinite, [angle, clear, pad, *axis, *center]))
                or len(axis) != 3
                or len(center) != 3
                or abs(angle - expected) > 0.15
                or not 0.001 < pad < 0.02
                or clear < 0.18 + pad
                or not 0.01 < math.dist(axis, center) < 0.15
                or (pivot and math.dist(axis, pivot) > 0.001)
                or (
                    last
                    and not 0.0001
                    < math.dist(center, last)
                    <= 8 * (pad - 0.001) + 0.0001
                )
            ):
                return False
            last = center
            pivot = axis
        return True
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False


def candidate(root, row):
    i = row["index"]
    owner = row["subject"].rsplit("_", 1)[1]
    path = root / "folded" / (row["plan"] + "-op" + str(i))
    if not path.with_suffix(".json").exists():
        return None
    status = json.loads(path.with_suffix(".json").read_bytes())
    if (
        status.get("key") != row["plan"]
        or status.get("status") != "completed"
        or status.get("submitted") != i + 1
        or status.get("prefix_only") is not True
        or status.get("diagnostic_only") is not True
        or status.get("proxies", {}).get(owner)
        != {"original": "mail", "proxy": "paper"}
    ):
        return None
    meta = json.loads(path.with_suffix(".repair.json").read_bytes())
    with gzip.open(path.with_suffix(".graph.gz")) as file:
        reset = json.load(file)
    if digest(reset) != row["reset"]:
        return None
    raw = path.with_suffix(".audit").read_bytes()
    lines = raw.decode().splitlines()
    native = meta["indices"][i]
    verb = row["action"].upper()
    final = f"{native} live-{verb}:{i} {owner}"
    if (
        meta["drives"][-1:] != [final]
        or not verified_actions(meta["drives"], lines)
        or any(x.startswith("flap-block") for x in lines)
    ):
        return None
    from .calibrated_fixtures import event

    aliases = status["proxies"]
    original = row["events"] + [[row["action"], [row["subject"]]]]
    expected = []
    for action, args in original:
        names = []
        for arg in args:
            name, num = arg.rsplit("_", 1)
            if num in aliases:
                if aliases[num]["original"] != name or name not in ("mail", "button"):
                    return None
                name = aliases[num]["proxy"]
            names.append(name + "_" + num)
        expected.append([action, names])
    if list(map(event, meta["action_plan"])) != expected:
        return None
    if any(c.startswith(("[GRAB]", "[PUT", "[DROP]")) for c in meta["native_commands"]):
        return None
    captures = [
        x.split("\t") for x in lines if x.startswith(f"flap-step\t{native}\t{verb}\t")
    ]
    steps = [
        [int(t), float(a), float(c), float(p), vector(h), vector(f)]
        for _, _, _, t, a, c, p, h, f in captures
    ]
    record = dict(
        row,
        source="envelope",
        trace=sha256(path.with_suffix(".tsv.gz").read_bytes()).hexdigest(),
        audit=sha256(raw).hexdigest(),
    )
    record["measurement"] = {
        k: record[k] for k in ("prefix", "index", "trace", "audit", "reset")
    }
    record["measurement"].update(owner=owner, verb=verb, steps=steps)
    return record if certified(record) else None
