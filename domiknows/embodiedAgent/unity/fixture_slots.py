"""Generate candidate reset adjustments from observed containment and requested IDs."""

import re


def same_release(command, native, index=None, insertions=()):
    """Preserve both instance IDs, including order, through PUTIN translation."""
    pattern = r"\((?:\d+\.)?(\d+)\)"
    requested = re.findall(pattern, command)
    if command.startswith("[PUTBACK] ") and native.startswith("[PUTIN] "):
        original = native.replace("[PUTIN]", "[PUTBACK]", 1)
        receipt = [index, original, *map(int, requested)]
        if type(index) is not int or list(insertions).count(receipt) != 1:
            return False
        native = original
    return (
        command.startswith(("[PUTBACK] ", "[PUTIN] "))
        and (
            native.startswith("[PUTBACK] ")
            or (command.startswith("[PUTIN] ") and native.startswith("[PUTIN] "))
        )
        and len(requested) == 2
        and requested[0] != requested[1]
        and requested == re.findall(pattern, native)
    )


def candidates(reset, commands, *, geometry=False, selection=False):
    names = {
        node["id"]: node["class_name"].replace("_", "").lower()
        for node in reset["nodes"]
    }
    requested = {
        int(i) for line in commands for i in re.findall(r"\((?:\d+\.)?(\d+)\)", line)
    }
    fixtures = {
        int(i)
        for line in commands
        if line.startswith("[OPEN]")
        for i in re.findall(r"\((?:\d+\.)?(\d+)\)", line)
    }
    # Only use the multi-plate layout for a rack-loading sequence.
    packed = (
        sum(
            line.startswith("[PUTBACK] <plate>") and "<dishwasher>" in line
            for line in commands
        )
        >= 3
    )
    assigned = {}
    for edge in reset["edges"]:
        child, root = edge["from_id"], edge["to_id"]
        if (
            edge["relation_type"] != "INSIDE"
            or child not in requested
            or root not in fixtures
        ):
            continue
        fixture = names.get(root)
        item = names.get(child)
        if fixture == "cupboard" and (
            item in {"waterglass", "cup", "plate"} or (selection and item == "spectacles")
        ):
            kind = "shelf"
        elif geometry and fixture == "cupboard" and item == "water":
            kind = "bottle"
        elif fixture == "dishwasher" and item == "plate" and packed:
            kind = "rack"
        elif fixture == "dishwasher" and item == "dishsoap":
            kind = "tray"
        else:
            continue
        if child in assigned:
            raise ValueError("Ambiguous fixture containment")
        assigned[child] = (kind, root)
    return "".join(
        f"{kind} {root} {child}\n" for child, (kind, root) in sorted(assigned.items())
    )


def live_prefix(commands):
    """Only compact a measured faucet press followed by an independent native release."""
    return any(
        s.startswith("[PUSH] <faucet>") and commands[i + 1].startswith("[PUTBACK]")
        for i, s in enumerate(commands[:-1])
    )


def shelf_binding(root, base, row, scene, repair):
    """Match the achieved bottle pose in the measured opening and pickup."""
    from hashlib import sha256

    subject = row["subject"].rsplit("_", 1)[-1]
    requests = [
        s
        for s in repair.get("slot_requests", [])
        if s.startswith("bottle ") and s.split()[-1] == subject
    ]
    if not requests:
        return
    if len(requests) != 1:
        raise ValueError("Ambiguous bottle request")
    token = requests[0]
    cabinet = "cupboard_" + token.split()[1]
    opening = grab = None
    for i, (verb, args) in enumerate(row["events"]):
        if args == [cabinet] and verb in ("open", "close"):
            opening = i if verb == "open" else None
        if args == [row["subject"]] and verb == "grab":
            grab = i
    if opening is None or grab is None or opening >= grab:
        raise ValueError("Missing shelf access")
    history = scene.get("cabinet", {}).get(str(opening), {}).get("history", {})
    original = root / "isolated30" / (row["plan"] + "-op" + str(opening) + ".audit")
    raw = original.read_bytes()
    if (
        history.get("source") != "isolated30"
        or history.get("reset") != row["reset"]
        or history.get("audit_sha256") != sha256(raw).hexdigest()
    ):
        raise ValueError("Unbound shelf opening")

    def poses(lines):
        return [
            s
            for s in lines
            if s.startswith(
                ("shelf-rotation\t" + token + "\t", "fit-content\t" + token + "\t")
            )
        ]

    pickup = base.with_suffix(".audit").read_text().splitlines()
    initial = poses(raw.decode().splitlines())
    if (
        not initial
        or len(initial) > 2
        or not initial[-1].startswith("fit-content\t")
        or poses(pickup) != initial
        or f"shelf-extracted\t{grab}\t{subject}" not in pickup
    ):
        raise ValueError("Mismatched shelf placement or extraction")
    row["shelf_binding"] = {
        "opening": opening,
        "grab": grab,
        "pose": initial,
        "audit": history["audit_sha256"],
    }


def textile_requests(reset, commands, original=None):
    """Include pre-existing, unrequested loads as well as requested garments."""
    names = {node["id"]: node["class_name"] for node in reset["nodes"]}
    machines = {int(x) for line in commands if "<washing_machine>" in line or "<washingmachine>" in line
                for x in re.findall(r"<washing_?machine> \((?:\d+\.)?(\d+)\)", line)}
    if original:
        washers = {n["id"] for n in original["nodes"] if n["class_name"]=="washing_machine"}
        machines.update(int(x) for line in commands for x in re.findall(r"<dishwasher> \((?:\d+\.)?(\d+)\)",line)
                        if int(x) in washers)
    order = [int(x) for line in commands if line.startswith("[GRAB]")
             for x in re.findall(r"\((?:\d+\.)?(\d+)\)", line)]
    assignments = {}
    for edge in reset["edges"]:
        child, root = edge["from_id"], edge["to_id"]
        if (edge["relation_type"] != "INSIDE" or root not in machines
                or names.get(root) not in ("washingmachine", "dishwasher")
                or names.get(child) not in ("clothespants", "clothesshirt")):
            continue
        if child in assignments:
            raise ValueError("Ambiguous textile containment")
        assignments[child] = root
    def ranking(child):
        return order.index(child) if child in order else len(order)
    return "".join(f"textile {assignments[child]} {child}\n" for child in sorted(assignments,key=ranking,reverse=True))
