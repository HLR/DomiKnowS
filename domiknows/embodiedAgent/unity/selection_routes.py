"""Plan explicit intermediate moves without changing reference object IDs."""

import re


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
