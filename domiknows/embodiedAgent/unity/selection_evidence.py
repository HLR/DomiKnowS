"""Bind a selection retry to the original action sequence, allowing navigation only."""

import json
from hashlib import sha256

from .calibrated_fixtures import event
from .session import digest


def same_operations(events, commands, indices):
    try:
        if (
            not events
            or len(events) != len(indices)
            or len(indices) != len(set(indices))
            or sorted(indices) != indices
            or indices[-1] != len(commands) - 1
            or any(type(i) is not int or i < 0 for i in indices)
        ):
            return False
        mapped = dict(zip(indices, events))
        for i, line in enumerate(commands):
            verb, args = event(line)
            if i in mapped:
                if [verb, args] != mapped[i]:
                    return False
            elif verb not in ("walk", "find") or len(args) != 1:
                return False
        return True
    except (ValueError, TypeError, IndexError):
        return False


def candidate(root, base, row):
    if row["source"] not in ("checkpoint", "grip"):
        return None
    alt = root / "selected" / base.name
    first = base.with_suffix(".json")
    if not first.is_file() or not alt.with_suffix(".json").is_file():
        return None
    failed = json.loads(first.read_bytes())
    retry = json.loads(alt.with_suffix(".json").read_bytes())
    if (
        failed.get("status") != "unsuccessful"
        or retry.get("status") != "completed"
        or any(
            r.get("key") != row["plan"]
            or r.get("submitted") != row["index"]
            or r.get("prefix_only") is not True
            or r.get("diagnostic_only") is not True
            for r in (failed, retry)
        )
    ):
        return None
    meta = json.loads(alt.with_suffix(".repair.json").read_bytes())
    if (
        meta.get("drives")
        or not meta.get("geometry_search")
        or not meta.get("before_routes")
        or not same_operations(row["events"], meta["native_commands"], meta["indices"])
    ):
        return None
    row["recovery"] = {
        "method": "selection-route",
        "failed_attempt": sha256(first.read_bytes()).hexdigest(),
        "prefix": row["prefix"],
        "index": row["index"],
        "commands": meta["native_commands"],
        "indices": meta["indices"],
        "audit": sha256(alt.with_suffix(".audit").read_bytes()).hexdigest(),
        "trace": sha256(alt.with_suffix(".tsv.gz").read_bytes()).hexdigest(),
    }
    return alt


def bound(row, proof):
    return (
        row.get("source") in ("checkpoint", "grip")
        and proof.get("prefix") == row.get("prefix") == digest(row["events"])
        and proof.get("index") == row.get("index") == len(row["events"])
        and proof.get("audit") == row.get("audit")
        and proof.get("trace") == row.get("trace")
        and len(proof.get("failed_attempt", "")) == 64
        and same_operations(row["events"], proof.get("commands"), proof.get("indices"))
    )
