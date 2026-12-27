"""Rejected diagnostic alternatives. Never used in the reported safety replay."""

import re

REF = re.compile(r"\((?:\d+\.)?(\d+)\)")


def route(script, scene):
    """Unity folds WALK(room), WALK(object) into a single constrained lookup."""
    nodes = {n["id"]: n for n in scene["nodes"]}
    rooms = {k for k, n in nodes.items() if n.get("category") == "Rooms"}
    locations = {
        (e["from_id"], e["to_id"])
        for e in scene["edges"]
        if e["relation_type"] == "INSIDE" and e["to_id"] in rooms
    }
    native, indices = [], []
    for line in script:
        if native and line.startswith("[WALK]") and native[-1].startswith("[WALK]"):
            room, target = int(REF.findall(native[-1])[0]), int(REF.findall(line)[0])
            destinations = [b for a, b in locations if a == target]
            if room in rooms and target not in rooms and len(destinations) == 1 and destinations[0] != room:
                # The requested room must still be visited. Anchor at a fixture
                # explicitly used later, only if the binding is unique.
                anchors = {
                    int(i)
                    for action in script
                    for i in REF.findall(action)
                    if (int(i), room) in locations and nodes[int(i)]["class_name"] == "sink"
                }
                if len(anchors) == 1:
                    dest = destinations[0]
                    native.extend(
                        [
                            f"[WALK] <sink> ({next(iter(anchors))})",
                            f"[WALK] <{nodes[dest]['class_name']}> ({dest})",
                        ]
                    )
        # A placement and a re-grasp may be separated from their operands
        # by a visit to a different object. Restore the approach explicitly.
        if native and line.startswith(("[PUTBACK]", "[GRAB]", "[SWITCHON]", "[SWITCHOFF]")):
            target = line.rsplit("<", 1)[1]
            if not native[-1].endswith("<" + target) or native[-1].startswith("[PUTBACK]"):
                native.append("[FIND] <" + target)
        indices.append(len(native))
        native.append(line)
    return native, indices


def insertions(script, scene):
    """Calibrated placement inside a basin or appliance with no top support."""
    nodes = {n["id"]: n for n in scene["nodes"]}
    native, receipts = [], []
    for index, line in enumerate(script):
        ids = [int(i) for i in REF.findall(line)]
        if len(ids) == 2 and line.startswith("[PUTBACK]"):
            article, receiver = (nodes[i] for i in ids)
            props = receiver.get("properties", ())
            if (
                receiver["class_name"] in {"sink", "dishwasher"}
                and "CONTAINERS" in props
                and "SURFACES" not in props
                and "GRABBABLE" in article.get("properties", ())
            ):
                receipts.append([index, line, *ids])
                line = line.replace("[PUTBACK]", "[PUTIN]", 1)
        native.append(line)
    return native, receipts
