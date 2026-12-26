"""Meter a pourable cleaning product before its native PUTBACK on a plate."""

import re


def plate_meter(script, graph):
    if len(script) < 2:
        return None
    match = re.fullmatch(
        r"\[PUTBACK\] <dish_soap> \((\d+)\) <plate> \((\d+)\)", script[-1]
    )
    if not match:
        return None
    source, target = map(int, match.groups())
    nodes = {n["id"]: n for n in graph["nodes"]}
    if (
        source == target
        or nodes.get(source, {}).get("class_name") != "dish_soap"
        or nodes.get(target, {}).get("class_name") != "plate"
        or "POURABLE" not in nodes[source].get("properties", [])
        or "RECIPIENT" not in nodes[target].get("properties", [])
    ):
        return None
    held = False
    for cmd in script[:-1]:
        if cmd == f"[GRAB] <dish_soap> ({source})":
            held = True
        elif (
            cmd.startswith(("[PUTBACK]", "[PUTIN]", "[PUTOBJBACK]", "[DROP]"))
            and f"({source})" in cmd
        ):
            held = False
    if not held:
        return None
    return f"{len(script) - 2} live-POUR:{len(script) - 1} {source} {target}"


def approach_plate(script, indices):
    """Walk to a stationary plate before the FIND callback starts metering."""
    if len(script) < 2:
        return script, indices
    match = re.fullmatch(r"\[FIND\] <plate> \((\d+)\)", script[-2])
    if not match or not re.fullmatch(
        r"\[PUTBACK\] <dish_soap> \(\d+\) <plate> \(" + match[1] + r"\)", script[-1]
    ):
        return script, indices
    at = len(script) - 2
    walk = script[at].replace("[FIND]", "[WALK]")
    return script[:at] + [walk] + script[at:], [i + int(i >= at) for i in indices]


def _held_plate(lines, step, receiver):
    """Check that the measured plate surface was present for every parcel."""
    import math

    def vector(text):
        x, y, z = map(float, text.strip("()").split(","))
        if not all(map(math.isfinite, (x, y, z))):
            raise ValueError("Nonfinite surface observation")
        return x, y, z

    (face,) = [s.split("\t") for s in lines if s.startswith("selected-face\t")]
    _, native, triangle, point, normal = face
    if (
        int(native) != step
        or int(triangle) < 0
        or int(triangle) % 3
        or vector(normal)[1] < 0.3
        or abs(math.hypot(*vector(normal)) - 1) > 1e-4
    ):
        return False
    owner = receiver.rsplit("_", 1)[1]
    collider = None
    ready = False
    hits = 0
    for line in lines:
        if line.startswith("held-mesh-query\t" + owner + "\t"):
            _, _, identity, size = line.split("\t")
            if min(vector(size)) <= 0 or collider not in (None, identity):
                return False
            collider = identity
            ready = True
        if line.startswith(f"parcel-hit\t{step}\t"):
            _, _, origin, impact = line.split("\t")
            start, end = vector(origin), vector(impact)
            if (
                not ready
                or start[1] <= end[1]
                or math.hypot(start[0] - end[0], start[2] - end[2]) > 0.001
                or math.dist(end, vector(point)) > 0.002
            ):
                return False
            hits += 1
            ready = False
    return hits == 11


def parcel_paths(lines, step):
    """Check all measured vertical parcel segments including the dry alignment."""
    import math

    def xyz(value):
        if not value.startswith("(") or not value.endswith(")"):
            raise ValueError("Malformed parcel position")
        values = tuple(map(float, value[1:-1].split(",")))
        if len(values) != 3 or not all(map(math.isfinite, values)):
            raise ValueError("Nonfinite parcel position")
        return values

    count = 0
    try:
        for line in lines:
            if not line.startswith(f"parcel-hit\t{step}\t"):
                continue
            _, _, origin, impact = line.split("\t")
            a, b = xyz(origin), xyz(impact)
            if a[1] <= b[1] or math.hypot(a[0]-b[0], a[2]-b[2]) > .001:
                return False
            count += 1
        return count == 11
    except (ValueError, TypeError, AttributeError):
        return False


def bound_dose(row):
    """Bind the entire measured discharge to this plate and grasp prefix."""
    from hashlib import sha256
    from .asset_trials import dose_receipt
    from .calibrated_fixtures import event, identities, TRANSFER
    from .session import digest

    m = row.get("measurement") or {}
    if (
        row.get("rule") != TRANSFER
        or row.get("action") != "putback"
        or identities(row) != ("dish_soap", "plate")
        or row.get("source") != "meter"
    ):
        return False
    try:
        audit = m["record"]
        script = m["commands"]
        from .live_actions import native_window

        if not native_window(m["markers"], len(script) - 1, "PUTBACK"):
            return False
        commands = [event(x) for x in script]
        expected = [*row["events"], event(row["command"])]
        step = len(script) - 2
        lines = audit.splitlines()
        if not parcel_paths(lines, step):
            return False
        held = commands[-2] == ["grab", [row["destination"]]]
        if held:
            if (
                commands != expected
                or m["indices"] != list(range(len(script)))
                or not _held_plate(lines, step, row["destination"])
            ):
                return False
        elif (
            commands[-2] != ["find", [row["destination"]]]
            or commands[-3] != ["walk", [row["destination"]]]
            or commands[:-3] + commands[-2:] != expected
            or m["indices"] != list(range(step - 1)) + [step, step + 1]
        ):
            return False
        if (
            row["index"] != len(expected) - 1
            or digest(row["events"]) != row["prefix"]
            or commands[-1] != ["putback", [row["destination"], row["subject"]]]
            or sha256(audit.encode()).hexdigest() != row["audit"]
            or m["reset"] != row["reset"]
            or m["trace"] != row["trace"]
        ):
            return False
        spec = plate_meter(script, {"nodes": m["articles"]})
        if not spec or spec != m["spec"] or not dose_receipt(audit, spec):
            return False
        markers = [
            line.split("\t")[:2]
            for line in lines
            if line.startswith(("wrap\t", "resume\t"))
        ]
        required = [
            [tag, str(i)] for i in range(len(script)) for tag in ("wrap", "resume")
        ]
        # A leading room WALK can share the next WALK's navigation segment.
        if (
            held
            and commands[0][0] == commands[1][0] == "walk"
            and markers[:2] == [["wrap", "0"], ["wrap", "1"]]
        ):
            required.pop(1)
        return markers == required and lines.index(f"wrap\t{step}") < lines.index(
            "live-start\t" + spec
        ) < lines.index(f"wrap\t{step + 1}")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False
