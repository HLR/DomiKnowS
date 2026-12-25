"""Calibrated routes may start from a completed, measured grasp prefix."""

import re


def jobs(scripts, missing):
    return [
        {
            "key": k,
            "label": f"{k}-op{i}",
            "limit": i,
            "source": "vh",
            "cmd": scripts[k][i],
        }
        for k, i in sorted(missing)
        if i and scripts[k][i].startswith("[PUTBACK]")
    ]


def grasp(row):
    last = None
    for i, (verb, args) in enumerate(row["events"]):
        if not args or args[-1] != row["subject"]:
            continue
        if verb == "grab":
            last = i
        elif verb in ("drop", "putin", "putback", "puton", "release", "give"):
            last = None
    if last is None:
        raise ValueError("No outstanding grasp")
    return last


def snapshot(row, repair, result, windows, data):
    if (
        not repair.get("refined")
        or result["status"] != "completed"
        or result["submitted"] != row["index"]
        or not result["prefix_only"]
        or len(repair["indices"]) != row["index"]
        or not data
    ):
        raise ValueError("No complete checkpoint")
    windows = list(windows)
    from .carried_payload import held_others

    other_grasps = sorted(held_others(row))
    for other in other_grasps:
        matches = {
            args[0]
            for verb, args in row["events"]
            if verb == "grab" and args[0].endswith("_" + other)
        }
        if len(matches) != 1:
            raise ValueError("Ambiguous second grasp")
        step = grasp(dict(row, subject=next(iter(matches))))
        marker = repair["indices"][step]
        if (
            not re.fullmatch(
                r"\[GRAB\] <[^>]+> \(" + other + r"\)",
                repair["native_commands"][marker],
            )
            or sum(j == marker and v == "GRAB" and b > a for j, v, a, b in windows) != 1
        ):
            raise ValueError("Unbound second grasp")
        parts, shapes, series = data
        ids = [
            j
            for j in parts
            if parts[j][0] == other
            and parts[j][4] == "False"
            and shapes[j][4] != "empty"
        ]
        if not ids or not all(
            any(r[1] == (marker, "GRAB") and r[2] == "disabled" for r in series[j])
            for j in ids
        ):
            raise ValueError("Second gripper did not hold article")
    i = grasp(row)
    n = repair["indices"][i]
    owner = row["subject"].rsplit("_", 1)[1]
    command = repair["native_commands"][n]
    if (
        not re.fullmatch(r"\[GRAB\] <[^>]+> \(" + owner + r"\)", command)
        or sum(j == n and v == "GRAB" and b > a for j, v, a, b in windows) != 1
    ):
        raise ValueError("Unbound native grasp")
    parts, shapes, series = data
    ids = [
        j
        for j in parts
        if parts[j][0] == owner and parts[j][4] == "False" and shapes[j][4] != "empty"
    ]
    if not ids:
        raise ValueError("No payload collider")
    for j in ids:
        history = series[j]
        if (
            not history
            or history[-1][2] != "disabled"
            or not any(x[1] == (n, "GRAB") and x[2] == "disabled" for x in history)
        ):
            raise ValueError("Unverified held state")
    return {
        "grab": i,
        "other_grasps": other_grasps,
        "native": n,
        "owner": owner,
        "prefix": row["prefix"],
        "trace": row["trace"],
        "poses": [list(series[j][-1][3][:7]) for j in sorted(ids)],
    }


def bound(row):
    m = row.get("measurement") or {}
    cp = row.get("checkpoint") or {}
    return (
        row["action"] == "putback"
        and cp.get("grab") == grasp(row)
        and cp.get("owner") == row["subject"].rsplit("_", 1)[1]
        and cp.get("prefix") == row["prefix"]
        and cp.get("trace") == row["trace"]
        and cp.get("native", -1) >= 0
        and m.get("slot")
        and m.get("route") != "measured"
        and m.get("waypoints")
        and m["waypoints"][0] in cp.get("poses", [])
    )
