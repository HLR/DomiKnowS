"""Bind a recovery run only when the original prefix failed before the assay."""

import json
from hashlib import sha256
from pathlib import Path


def recover(root, base, row):
    primary = Path(str(base) + ".json")
    alternate = root / "retry" / base.name
    result = Path(str(alternate) + ".json")
    if (
        row["source"] not in ("checkpoint", "grip")
        or not primary.is_file()
        or not result.is_file()
    ):
        return base
    first = json.loads(primary.read_text())
    next_run = json.loads(result.read_text())
    if (
        first["status"] == "completed"
        or next_run["status"] != "completed"
        or any(
            r["key"] != row["plan"]
            or r.get("submitted") != row["index"]
            or not r.get("prefix_only")
            for r in (first, next_run)
        )
    ):
        return base
    audit = Path(str(alternate) + ".audit").read_text().splitlines()
    if not any(x.startswith("view-retry\t") for x in audit):
        return base
    row["recovery"] = {
        "method": "visibility",
        "failed_attempt": sha256(primary.read_bytes()).hexdigest(),
        "prefix": row["prefix"],
        "index": row["index"],
    }
    return alternate


def verified(row):
    receipt = row.get("recovery")
    if receipt is None:
        return True
    return (
        row.get("source") in ("checkpoint", "grip")
        and receipt.get("method") == "visibility"
        and receipt.get("prefix") == row["prefix"]
        and receipt.get("index") == row["index"]
        and len(receipt.get("failed_attempt", "")) == 64
    )


def hold(p, owner, fields, before):
    """Simulated locked second gripper. Use a padded volume through the full route."""
    import numpy as np

    from .carried_payload import swept_obstacle

    if len(before) < 2 or before[-1][0] <= before[-2][0]:
        return None
    if before[-2][2] != "disabled" or before[-1][2] != "disabled":
        return None
    result = swept_obstacle(p, owner, fields, before[:-1], before[-1:])
    if not result:
        return None
    body, e = result
    p.removeBody(body[0])
    if e["step"] > 0.001:
        return None
    lo = np.array(e["lower"]) - 0.10
    hi = np.array(e["upper"]) + 0.10
    center = (lo + hi) / 2
    half = (hi - lo) / 2
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half.tolist())
    handle = p.createMultiBody(0, shape, basePosition=center.tolist())
    return (
        (handle, (*center, 0, 0, 0, 1, 1, 1, 1), float(np.linalg.norm(half)), "locked"),
        dict(e, lower=lo.tolist(), upper=hi.tolist(), mode="locked", padding=0.10),
    )
