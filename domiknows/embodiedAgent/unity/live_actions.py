"""Attach live actuator requests to native callbacks without changing reference object IDs."""

import re

ACTIONS = frozenset(
    [
        "POUR",
        "SQUEEZE",
        "WASH",
        "RINSE",
        "SCRUB",
        "WIPE",
        "PUSH",
        "TYPE",
        "READ",
        "PUTON",
        "PUTOFF",
        "LIE",
        "SLEEP",
    ]
)


def verified_actions(requests, lines):
    """Require one ordered, successful start/end/receipt per live operation."""
    expected = [
        (tag, spec)
        for spec in requests
        if " live-" in spec
        for tag in ("live-start", "live-end", "drive-complete")
    ]
    actual = []
    for line in lines:
        fields = line.split("\t")
        if fields[0] not in {"live-start", "live-end", "drive-complete"}:
            continue
        if len(fields) < 2:
            return False
        if fields[0] == "drive-complete" and " live-" not in fields[1]:
            continue
        if fields[0] != "live-start" and (len(fields) < 4 or fields[3] != "complete"):
            return False
        actual.append((fields[0], fields[1]))
    return expected == actual


def bind_actions(script, scene, drives, indices, *, original=None):
    """Emit the native subsequence and a separate, ordered list of required endpoints."""
    nodes = {n["id"]: n for n in scene["nodes"]}
    if len(nodes) != len(scene["nodes"]):
        raise ValueError("Ambiguous reset identity")
    commands, requests, mapping = [], [], []
    held = set()
    declared = {n["id"]:n["class_name"] for n in (original or {}).get("nodes",[])}
    for i, line in enumerate(script):
        name = line.partition("]")[0][1:]
        ids = [int(x) for x in re.findall(r"\((\d+)\)", line)]
        if (
            name == "PULL"
            and len(ids) == 1
            and nodes.get(ids[0], {}).get("class_name") == "towel"
        ):
            # The sheet proxy has no parser verb. Use the existing swept pull
            # fixture, retaining its obstruction and displacement checks.
            mapping.append(len(commands))
            requests.append(f"{len(commands)} pull {ids[0]}")
            commands.append(line.replace("[PULL]", "[WALK]", 1))
            continue
        envelope = (name in {"OPEN","CLOSE"} and len(ids)==1
                    and declared.get(ids[0])=="mail"
                    and nodes.get(ids[0],{}).get("class_name")=="paper")
        if name not in ACTIONS and not envelope:
            if name == "GRAB" and ids:
                held.add(ids[0])
            if name in {"PUTOBJBACK", "PUTBACK", "PUTIN", "DROP"} and ids:
                held.discard(ids[0])
            mapping.append(len(commands))
            commands.append(line)
            continue
        if (
            len(ids) != {"POUR": 2, "SLEEP": 0}.get(name, 1)
            or len(set(ids)) != len(ids)
            or not set(ids) <= nodes.keys()
            or not re.fullmatch(r"\[\w+\](?:\s+<\w+>\s*\(\d+\))*", line)
        ):
            raise ValueError("Invalid live action binding")
        if not commands:
            raise ValueError("No preceding native callback")
        if envelope or (original is not None and name=="TYPE"):
            find = "[FIND]" + line.split("]", 1)[1]
            if commands[-1]!=find:
                commands.append(find)
        if name in {"SCRUB", "WASH", "RINSE", "WIPE"} and ids[0] not in held:
            find = "[FIND]" + line.split("]", 1)[1]
            if commands[-1] != find and not (
                i
                and script[i - 1].startswith(("[SCRUB]", "[RINSE]", "[WASH]"))
                and script[i - 1].endswith(f"({ids[0]})")
            ):
                commands.append(find)
        host = len(commands) - 1
        mapping.append(host)
        # Multiple actions may follow a single grab. Preserve their order and
        # distinguish repeated actions with the pre-compaction instruction index.
        requests.append(" ".join([str(host), f"live-{name}:{i}", *map(str, ids)]))
        # A two-handed pour leaves no hand for the next door handle.
        if (
            name == "POUR"
            and held == set(ids)
            and i + 1 < len(script)
            and script[i + 1].startswith("[CLOSE]")
        ):
            commands.append(
                "[PUTOBJBACK] " + line.split("]", 1)[1].strip().split(")", 1)[0] + ")"
            )
            held.remove(ids[0])
    for drive in drives:
        old, fields = drive.split(" ", 1)
        requests.append(f"{mapping[int(old)]} {fields}")
    requests.sort(key=lambda s: (int(s.split()[0]), s.split()[1].startswith("live-")))
    return commands, requests, [mapping[i] for i in indices]


def valid_window(proof, logical, native, command):
    """Bind a later native operation to its exact uncompacted precursor list."""
    try:
        plan = proof["action_plan"]
        ids = {int(x) for line in plan for x in re.findall(r"\((\d+)\)", line)}
        scene = {"nodes": [{"id": x} for x in ids]}
        commands, drives, indices = bind_actions(plan, scene, [], range(len(plan)))
        routing = "before_routes" in proof
        navigation = set()
        if routing:
            if commands != proof["before_routes"] or set(indices) != set(range(len(commands))):
                return False
            # Reconstruct the one-to-one mapping of native operations. Only
            # navigation can intervene. Returning/regrasping an object changes
            # occupancy and must have an independent transfer assay.
            routed = proof["native_commands"]
            if len(proof["indices"]) != len(indices):
                return False
            mapping = [proof["indices"][indices.index(i)] for i in range(len(commands))]
            if (mapping != sorted(set(mapping)) or mapping[0] < 0
                    or mapping[-1] != len(routed)-1
                    or any(routed[j] != commands[i] for i,j in enumerate(mapping))):
                return False
            navigation = set(range(len(routed))) - set(mapping)
            if any(not re.fullmatch(r"\[(WALK|FIND)\] <\w+> \(\d+\)",routed[j]) for j in navigation):
                return False
            commands = routed
            drives = [str(mapping[int(s.split()[0])])+" "+s.split(" ",1)[1] for s in drives]
            indices = [mapping[i] for i in indices]
        if not drives and not (routing and navigation and proof.get("reference_prefix")==plan
                               and len(plan)==logical+1 and not proof.get("support_proxy")):
            return False
        if (commands, drives, indices) != (
            proof["native_commands"],
            proof["drives"],
            proof["indices"],
        ):
            return False
        if (
            native < 0 or (not routing and native >= logical)
            or indices[logical] != native
            or indices.count(native) != 1
        ):
            return False
        if any(s.startswith(f"{native} ") for s in drives):
            return False
        original = re.sub(r"\(\d+\.(\d+)\)", r"(\1)", command)
        # Only the existing dry support reconstruction can change this
        # receiver label. The source and receiver IDs must be identical.
        if original != commands[native] and proof.get("support_proxy"):
            match = re.fullmatch(
                r"\[PUTBACK\] <plate> \((\d+)\) <dishrack> \((\d+)\)", original
            )
            if (
                not match
                or match[1] == match[2]
                or proof["support_proxy"] != [match[2], "dishrack", "papertray"]
            ):
                return False
            original = original.replace("<dishrack>", "<papertray>")
        if original != commands[native] or not original.startswith(
            ("[PUTBACK]", "[OPEN]", "[CLOSE]")
        ):
            return False
        # A compensating PUTOBJBACK inserted by the controller changes occupancy.
        # It cannot establish the logical state of a reference that omitted it.
        if set(indices[: logical + 1]) != set(range(native + 1)) - navigation:
            return False
        if not native_window(proof["windows"], native, original.split("]")[0][1:]):
            return False
        resumes = proof["resumes"]
        if len(resumes) != len(proof["windows"]):
            return False
        previous = -1
        for line in resumes:
            tag, slot, tick = line.split("\t")
            if tag != "resume" or slot != str(native) or not tick.isdigit() or int(tick) <= previous:
                return False
            previous = int(tick)
        return True
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return False


def native_window(markers, native, action):
    """Unity can emit an approach and the target motion under one script index."""
    if not markers or len(markers) > 2:
        return False
    last = -1
    try:
        for i, marker in enumerate(markers):
            slot, verb, start, end = marker.split()
            if (slot != str(native) or verb != (action if i == len(markers)-1 else "WALK")
                    or not last < int(start) < int(end)):
                return False
            last = int(end)
    except (ValueError, TypeError, AttributeError):
        return False
    return True
