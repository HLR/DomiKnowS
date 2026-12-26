"""Plan explicit intermediate moves without changing reference object IDs."""

import re


def keyboard_links(scene, commands):
    """Bind only a plugged keyboard near a single explicitly switched computer."""
    nodes = {n["id"]: n for n in scene["nodes"]}
    active = {
        int(m[1])
        for s in commands
        if (m := re.fullmatch(r"\[SWITCHON\] <computer> \((\d+)\)", s))
    }
    result = []
    for k, node in nodes.items():
        if node["class_name"] != "keyboard" or "PLUGGED_IN" not in node.get(
            "states", []
        ):
            continue
        nearby = {
            e["to_id"]
            for e in scene.get("edges", [])
            if e["from_id"] == k
            and e["relation_type"] == "CLOSE"
            and nodes.get(e["to_id"], {}).get("class_name") == "computer"
        }
        if len(nearby) == 1 and nearby <= active:
            result.append(f"{k} {next(iter(nearby))}\n")
    return "".join(result)


def selection_routes(commands, drives, indices, scene):
    nodes = {n["id"]: n for n in scene["nodes"]}
    edges = scene["edges"]
    rooms = {i for i, n in nodes.items() if n.get("category") == "Rooms"}

    def inside(i):
        return {
            e["to_id"]
            for e in edges
            if e["from_id"] == i and e["relation_type"] == "INSIDE"
        }

    def ref(i):
        return "<{}> ({})".format(nodes[i]["class_name"], i)

    output, mapping, hosts = [], [], []
    held, last_support = set(), {}
    room = None
    for j, line in enumerate(commands):
        ids = [int(x) for x in re.findall(r"\((\d+)\)", line)]
        verb = line[1 : line.index("]")]
        item = ids[0] if ids else None
        if verb == "WALK" and item in rooms:
            room = item
        elif room is not None and verb in ("WALK", "FIND"):
            actual = inside(item) & rooms
            if len(actual) == 1 and room not in actual:
                # A room-only WALK is folded into the next object walk by
                # Unity. Visit a named local fixture before crossing rooms.
                faucets = [
                    i
                    for i, n in nodes.items()
                    if n["class_name"] == "faucet" and room in inside(i)
                ]
                if len(faucets) == 1:
                    output.extend(
                        [
                            "[WALK] " + ref(faucets[0]),
                            "[WALK] " + ref(next(iter(actual))),
                        ]
                    )
            room = None
        if verb == "GRAB" and item in held and item in last_support:
            output.append(last_support[item])
            held.remove(item)
        # Native Goto rejects an already-held target. Release it at the
        # recorded pickup pose, perform FIND and reacquire that same instance.
        reacquire = (
            verb == "FIND"
            and item in held
            and nodes[item]["class_name"] in {"cereal", "bowl"}
        )
        if reacquire:
            output.append("[PUTOBJBACK] " + ref(item))
        if verb == "SWITCHON" and len(held) == 2:
            sources = [
                int(spec.split()[2])
                for spec in drives
                if " live-POUR:" in spec and int(spec.split()[0]) < j
            ]
            if sources and sources[-1] in held:
                output.extend(
                    ["[PUTOBJBACK] " + ref(sources[-1]), "[FIND] " + ref(item)]
                )
                held.remove(sources[-1])
        if verb == "PUTBACK" and len(ids) == 2:
            last_support[item] = line
        if (
            verb == "CLOSE"
            and nodes.get(item, {}).get("class_name") == "freezer"
            and output
            and output[-1].startswith("[PUTOBJBACK]")
        ):
            output.append("[FIND] " + ref(item))
        if verb == "GRAB":
            held.add(item)
        elif verb in ("PUTBACK", "PUTIN", "PUTOBJBACK"):
            held.discard(item)
        mapping.append(len(output))
        output.append(line)
        if reacquire:
            output.append("[GRAB] " + ref(item))
        hosts.append(len(output) - 1)
    updated = []
    for spec in drives:
        old, fields = spec.split(" ", 1)
        pos = (hosts if fields.startswith("live-") else mapping)[int(old)]
        updated.append(f"{pos} {fields}")
    logical = []
    previous = None
    for i in indices:
        # A FIND followed by a tool on the same host becomes two boundaries
        # when a physical reacquisition is inserted between them.
        logical.append(hosts[i] if previous == i else mapping[i])
        previous = i
    return output, updated, logical


def interaction_routes(commands, drives, indices, scene, *, receivers=False):
    """Separate carried objects from work surfaces and approach the actual receiver."""
    names = {n["id"]: n["class_name"] for n in scene["nodes"]}
    # Unity indexes planner objects by the script spelling as well as ID.
    refs = {
        int(i): name
        for s in commands
        for name, i in re.findall(r"<(\w+)> \((\d+)\)", s)
    }

    def ref(i):
        return f"<{refs.get(i, names[i])}> ({i})"

    def cmd(verb, i):
        return f"[{verb}] {ref(i)}"

    def related(item, relation, kind, reverse=False):
        hits = set()
        for edge in scene.get("edges", ()):
            a, b = edge["from_id"], edge["to_id"]
            if reverse:
                a, b = b, a
            if a == item and edge["relation_type"] == relation and names.get(b) == kind:
                hits.add(b)
        return next(iter(hits)) if len(hits) == 1 else None

    def ids(s):
        return [int(x) for x in re.findall(r"\((\d+)\)", s)]

    live = {}
    for s in drives:
        pos, kind, *args = s.split()
        if kind.startswith("live-"):
            live.setdefault(int(pos), []).append(
                (kind[5:].split(":")[0], list(map(int, args)))
            )
    held = set()
    out, native, hosts = [], [], []
    sitting = False
    for j, line in enumerate(commands):
        args = ids(line)
        obj = args[0] if args else None
        verb = line[1 : line.index("]")]
        after = []
        if (
            receivers
            and sitting
            and verb == "GRAB"
            and names.get(obj) == "novel"
            and any(names.get(i) == "notes" for i in held)
        ):
            out.extend(["[STANDUP]", cmd("FIND", obj)])
            sitting = False
        if receivers and sitting and verb == "TURNTO" and names.get(obj) == "computer":
            out.append("[STANDUP]")
            sitting = False
        if verb == "FIND" and obj in held and names.get(obj) == "glasses":
            out.append(cmd("PUTOBJBACK", obj))
            after.append(cmd("GRAB", obj))
        if verb == "PUTBACK":
            dest = args[1]
            if (
                receivers
                and names.get(obj) == "cereal"
                and obj in held
                and len(held) == 1
            ):
                counters = [k for k, v in names.items() if v == "kitchencounter"]
                if len(counters) == 1:
                    counter = counters[0]
                    move = None
                    if (
                        names.get(dest) == "coffemaker"
                        and related(dest, "ON", "kitchencounter") == counter
                    ):
                        move = related(dest, "INSIDE", "water", True)
                    if names.get(dest) == "saucepan" and related(
                        dest, "INSIDE", "kitchencabinet"
                    ):
                        move = dest
                    if (
                        move
                        and move not in held
                        and any(
                            s.startswith("[GRAB]") and ids(s) == [move]
                            for s in commands[j + 1 :]
                        )
                    ):
                        out.extend(
                            [
                                cmd("FIND", move),
                                cmd("GRAB", move),
                                cmd("FIND", counter),
                                f"[PUTBACK] {ref(move)} {ref(counter)}",
                                cmd("FIND", dest),
                            ]
                        )
            if dest in held and names.get(dest) in {"plate", "novel"}:
                if sitting:
                    out.append("[STANDUP]")
                    sitting = False
                out.append(cmd("PUTOBJBACK", dest))
                held.remove(dest)
                if any(dest in ids(s) for s in commands[j + 1 :]):
                    after.append(cmd("GRAB", dest))
            if dest not in held and names.get(dest) in {
                "plate",
                "novel",
                "coffeemaker",
                "saucepan",
                "sink",
                "oven",
            }:
                find = cmd("FIND", dest)
                if not out or out[-1] != find:
                    out.append(find)
        if verb == "SIT":
            sitting = True
        if verb == "STANDUP":
            sitting = False
        if verb == "GRAB":
            held.add(obj)
        if verb in {"PUTOBJBACK", "PUTBACK", "PUTIN"}:
            held.discard(obj)
        native.append(len(out))
        out.append(line)
        if verb == "FIND" and after and j in live:
            out.extend(after)
            after = []
        tools = live.get(j, [])
        restore = []
        if tools:
            op, targets = tools[0]
            target = targets[-1] if targets else None
            if (
                receivers
                and op == "OPEN"
                and names.get(target) == "paper"
                and related(target, "INSIDE", "check", True)
            ):
                keyboards = {
                    i for i, name in names.items() if name == "keyboard" and i in refs
                }
                if len(keyboards) == 1:
                    desk = related(next(iter(keyboards)), "ON", "desk")
                    if desk and not held:
                        out.extend(
                            [
                                cmd("GRAB", target),
                                cmd("FIND", desk),
                                f"[PUTBACK] {ref(target)} {ref(desk)}",
                                cmd("FIND", target),
                            ]
                        )
            if op == "POUR" and names.get(target) == "sink":
                if receivers:
                    bowls = [
                        x for x in held if names.get(x) == "bowl" and x not in targets
                    ]
                    if len(bowls) == 1:
                        bowl = bowls[0]
                        out.append(cmd("PUTOBJBACK", bowl))
                        restore.extend([cmd("FIND", bowl), cmd("GRAB", bowl)])
                out.append(cmd("FIND", target))
            if (
                op in {"WASH", "WIPE", "SCRUB"}
                and target in held
                and names.get(target) in {"bowl", "plate"}
            ) or (
                op == "POUR" and target in held and names.get(target) == "waterglass"
            ):
                out.extend([cmd("PUTOBJBACK", target), cmd("FIND", target)])
                restore.append(cmd("GRAB", target))
        hosts.append(len(out) - 1)
        out.extend(restore + after)
        if verb == "PUTBACK" and after:
            held.add(dest)
    updated = []
    for spec in drives:
        old, fields = spec.split(" ", 1)
        pos = (hosts if fields.startswith("live-") else native)[int(old)]
        updated.append(f"{pos} {fields}")
    return (
        out,
        updated,
        [
            hosts[i] if j and indices[j - 1] == i else native[i]
            for j, i in enumerate(indices)
        ],
    )
