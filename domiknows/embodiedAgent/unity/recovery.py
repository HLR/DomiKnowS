"""Bind a recovery run only when the original prefix failed before the assay."""

import json
from hashlib import sha256
from pathlib import Path


def recover(root, base, row):
    primary = Path(str(base) + ".json")
    # A mobile side camera may have selected an occluded grasp approach.
    # Retry a fixed central view only on a failed native grip prefix.
    center = root / "center" / base.name
    second = Path(str(center) + ".json")
    if row["source"] == "grip" and primary.is_file() and second.is_file():
        failed = json.loads(primary.read_text())
        replay = json.loads(second.read_text())
        if (
            failed["status"] != "completed"
            and "visibility" in str(failed.get("message", "")).lower()
            and replay["status"] == "completed"
            and all(
                r.get("key") == row["plan"]
                and r.get("submitted") == row["index"]
                and r.get("prefix_only") is True
                for r in (failed, replay)
            )
        ):
            lines = Path(str(center) + ".audit").read_text().splitlines()
            if any(x.startswith("shelf-visible\t") for x in lines):
                row["recovery"] = {
                    "method": "center-view",
                    "failed_attempt": sha256(primary.read_bytes()).hexdigest(),
                    "prefix": row["prefix"],
                    "index": row["index"],
                }
                return center
    live = root / "pregrip" / base.name
    if (
        row["source"] == "grip"
        and primary.is_file()
        and live.with_suffix(".json").is_file()
    ):
        failed = json.loads(primary.read_text())
        replay = json.loads(live.with_suffix(".json").read_text())
        if (
            failed["status"] != "completed"
            and replay["status"] == "completed"
            and all(
                r.get("key") == row["plan"]
                and r.get("submitted") == row["index"]
                and r.get("prefix_only") is True
                for r in (failed, replay)
            )
        ):
            from .fixture_trials import drive_endpoints

            repair = json.loads(live.with_suffix(".repair.json").read_text())
            audit = live.with_suffix(".audit").read_text()
            if (
                repair.get("geometry_search")
                and repair.get("action_plan")
                and len(repair["indices"]) == row["index"]
                and any(" live-" in spec for spec in repair["drives"])
                and drive_endpoints(repair, audit, row["events"])
            ):
                row["recovery"] = {
                    "method": "live-grip",
                    "prefix": row["prefix"],
                    "index": row["index"],
                    "failed_attempt": sha256(primary.read_bytes()).hexdigest(),
                    "audit": sha256(
                        live.with_suffix(".audit").read_bytes()
                    ).hexdigest(),
                }
                return live
    from .selection_evidence import candidate

    selected = candidate(root, base, row)
    if selected is not None:
        return selected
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
    if receipt.get("method") == "selection-route":
        from .selection_evidence import bound

        return bound(row, receipt)
    if receipt.get("method") == "basin-reach":
        from .basin_reach import bound

        return bound(row, receipt)
    return (
        row.get("source") in ("checkpoint", "grip")
        and (
            receipt.get("method") == "visibility"
            or (
                row["source"] == "grip"
                and receipt.get("method") == "live-grip"
                and receipt.get("audit")
                and receipt.get("audit") == row.get("audit")
            )
            or (row["source"] == "grip" and receipt.get("method") == "center-view")
        )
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


def mounted_prefix(row, repair, audit, result):
    """Recognize only a native one-to-one approach through the opening."""
    if (
        row["source"] != "appliance30"
        or not repair.get("adaptive")
        or row["action"] != "open"
        or row["subject"].rsplit("_", 1)[0] != "dishwasher"
        or not result.get("prefix_only")
        or result.get("status") != "completed"
        or result.get("key") != row["plan"]
        or result.get("submitted") != row["index"] + 1
        or repair.get("removed")
        or repair.get("drives")
        or repair.get("insertions")
        or result.get("proxies")
        or repair.get("indices") != list(range(row["index"] + 1))
    ):
        return None
    if sum(s.startswith("fixture-placement\t") for s in audit.splitlines()) != 1:
        return None
    if "fixture-absent" in audit or "layout-skipped" in audit:
        return None
    receipt = {
        "commands": repair.get("native_commands", []),
        "layout": repair.get("layout", []),
        "trace": row["trace"],
        "audit": row["audit"],
    }
    return receipt if check_mount(row, receipt) else None


def check_mount(row, receipt):
    from .calibrated_fixtures import event

    if not receipt or not receipt.get("layout"):
        return False
    if (
        str(receipt["layout"][0]) != row["subject"].rsplit("_", 1)[1]
        or receipt.get("trace") != row["trace"]
        or receipt.get("audit") != row["audit"]
    ):
        return False
    expected = [*row["events"], event(row["command"])]
    if not all(v in ("find", "walk") for v, args in expected[:-1]):
        return False

    def normalize(items):
        return [
            (
                v,
                [
                    (s.rsplit("_", 1)[0].replace("_", ""), s.rsplit("_", 1)[1])
                    for s in args
                ],
            )
            for v, args in items
        ]

    return normalize(map(event, receipt["commands"])) == normalize(expected)
