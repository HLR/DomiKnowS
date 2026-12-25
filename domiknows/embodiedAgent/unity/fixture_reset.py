"""Explicit counterfactual repairs for the pinned legacy kitchen, never certification."""

import re
from copy import deepcopy

REF = re.compile(r"\((?:\d+\.)?(\d+)\)")


def prepare(original, script):
    scene = deepcopy(original)
    nodes = {n["id"]: n["class_name"].replace("_", "").lower() for n in scene["nodes"]}
    edges = {(e["from_id"], e["relation_type"], e["to_id"]) for e in scene["edges"]}
    edits = []
    coffee = False
    for line in script:
        ids = [int(x) for x in REF.findall(line)]
        if (
            line.startswith(("[OPEN]", "[CLOSE]"))
            and ids == [290]
            and nodes.get(290) in ("coffemaker", "coffeemaker")
        ):
            coffee = True
        if not line.startswith(("[PUTBACK]", "[PUTIN]")) or len(ids) != 2:
            continue
        item, target = ids
        inside = item, "INSIDE", target
        if nodes.get(target) != "dishwasher" or inside not in edges:
            continue
        supports = [
            b
            for a, r, b in edges
            if a == item and r == "ON" and nodes.get(b) in ("kitchencounter", "table")
        ]
        if len(supports) != 1 or not all(
            (i, "INSIDE", 201) in edges for i in (target, item)
        ):
            continue
        if not any(
            s.startswith("[GRAB]") and [int(x) for x in REF.findall(s)] == [item]
            for s in script[: script.index(line)]
        ):
            continue
        scene["edges"] = [
            e
            for e in scene["edges"]
            if (e["from_id"], e["relation_type"], e["to_id"]) != inside
        ]
        edges.remove(inside)
        edits.append(list(inside))
    fixtures = [
        i
        for i in nodes
        if nodes[i] == "dishwasher"
        and (i, "INSIDE", 201) in edges
        and any(
            s.startswith(("[OPEN]", "[CLOSE]")) and REF.findall(s) == [str(i)]
            for s in script
        )
    ]
    layout = []
    if len(fixtures) == 1 and nodes.get(226) == "table":
        dw = fixtures[0]
        layout = [dw] + sorted(a for a, r, b in edges if r == "INSIDE" and b == dw)
    return scene, {
        "removed": edits,
        "layout": layout,
        "coffee": coffee,
        "diagnostic_only": True,
    }


def pinned_layout(script, reset):
    """Only reposition the complete shell at the known kitchen table mount."""
    nodes = {n["id"]: n["class_name"].replace("_", "").lower() for n in reset["nodes"]}
    if nodes.get(226) != "table":
        return []
    ids = {
        int(REF.findall(s)[0])
        for s in script
        if s.startswith(("[OPEN]", "[CLOSE]")) and REF.findall(s)
    }
    roots = [i for i in ids if nodes.get(i) in ("dishwasher", "washingmachine")]
    if len(roots) != 1:
        return []
    root = roots[0]
    family = {root}
    edges = reset["edges"]
    if not any(
        e["from_id"] == root and e["to_id"] == 201 and e["relation_type"] == "INSIDE"
        for e in edges
    ):
        return []
    while True:
        extra = {
            e["from_id"]
            for e in edges
            if e["to_id"] in family and e["relation_type"] in ("INSIDE", "ON")
        } - family
        if not extra:
            break
        family.update(extra)
    return [root, *sorted(family - {root})]


def fixture_mounts(script, reset):
    """Move the entire pinned fixture and independently parented contents together."""
    targets = {
        int(REF.findall(s)[0])
        for s in script
        if s.startswith(("[OPEN]", "[CLOSE]")) and REF.findall(s)
    }
    for ident, model, shift in (
        (37, "PRE_FUR_Toilet_01", 0.05),
        (289, "PRE_APP_Fridge_01_06", -0.12),
    ):
        if ident not in targets or not any(
            n["id"] == ident and n.get("prefab_name") == model for n in reset["nodes"]
        ):
            continue
        family = {ident}
        while True:
            children = {
                e["from_id"]
                for e in reset["edges"]
                if e["to_id"] in family and e["relation_type"] in ("INSIDE", "ON")
            } - family
            if not children:
                break
            family.update(children)
        yield " ".join(map(str, [ident, model, shift, *sorted(family - {ident})]))


def calibrated_shells(scene, text):
    """Use a hinged appliance for washer access and a pilot light for the outlet."""
    substitutions = {}
    for node in scene["nodes"]:
        name = node["class_name"].lower().replace("_", "")
        ident = node["id"]
        if ident < 1000 or str(ident) not in REF.findall(text):
            continue
        proxy = {"washingmachine": "dishwasher", "electricaloutlet": "tablelamp"}.get(
            name
        )
        if name == "washingmachine":
            # Room-specific placement is keyed by the original class. Keep it
            # in bathrooms, overriding only the access shell in the prefab map.
            if any(
                e["from_id"] == ident
                and e["to_id"] == 1
                and e["relation_type"] == "INSIDE"
                for e in scene["edges"]
            ):
                continue
            scene["edges"] = [
                e
                for e in scene["edges"]
                if not (
                    e["from_id"] == ident
                    and e["relation_type"] == "ON"
                    and any(
                        x["id"] == e["to_id"]
                        and x["class_name"] == "basket_for_clothes"
                        for x in scene["nodes"]
                    )
                )
            ]
        if name == "light" and "<floor_lamp>" in text:
            proxy = "tablelamp"
        if proxy:
            substitutions[ident] = {"original": node["class_name"], "proxy": proxy}
            node["class_name"] = proxy

    def rename(m):
        change = substitutions.get(int(m[2]))
        return "<" + change["proxy"] + ">" + m[1] if change else m[0]

    return re.sub(r"<[^>]+>(\s*\((?:\d+\.)?(\d+)\))", rename, text), substitutions


def restore_pot(scene, reset):
    pots = [n for n in reset["nodes"] if n["id"] == 291]
    if (
        len(pots) != 1
        or pots[0].get("prefab_name") != "MOD_PRO_Coffeemaker_01_Pot_01"
        or "CAN_OPEN" not in pots[0]["properties"]
    ):
        return False
    if not any(
        n["id"] == 290 and n.get("prefab_name") == "PRE_APP_Coffeemaker_01"
        for n in reset["nodes"]
    ):
        return False
    existing = [n for n in scene["nodes"] if n["id"] == 291]
    if existing:
        return existing == pots
    scene["nodes"].extend(deepcopy(pots))
    scene["edges"].extend(
        deepcopy(e)
        for e in reset["edges"]
        if e["from_id"] == 291 and e["relation_type"] in ("INSIDE", "ON")
    )
    return True


def translate(script, coffee, calibrated=False, mounted=False):
    native, indices = [], []
    for line in script:
        # Legacy toilet starts upright even when its graph says CLOSED.
        # Record the settling stroke separately from the requested opening.
        if (
            mounted
            and line.startswith("[OPEN] <toilet>")
            and REF.findall(line) == ["37"]
            and not any(
                "<toilet>" in s and s.startswith(("[OPEN]", "[CLOSE]")) for s in native
            )
        ):
            native.append(line.replace("[OPEN]", "[CLOSE]", 1))
        # Legacy TOUCH pulses the switch. Restore the resting state before
        # the requested actuation. The state log must confirm each edge.
        if (
            calibrated
            and native
            and line.startswith("[SWITCHON] <tablelamp>")
            and native[-1] == line.replace("[SWITCHON]", "[TOUCH]", 1)
        ):
            native.append(line.replace("[SWITCHON]", "[SWITCHOFF]", 1))
        if (
            coffee
            and line.startswith(("[OPEN]", "[CLOSE]"))
            and REF.findall(line) == ["290"]
        ):
            native.append("[FIND] <coffeepot> (291)")
            line = line.split()[0] + " <coffeepot> (291)"
        indices.append(len(native))
        native.append(line)
    return native, indices


def laundry_reset(scene, script, replacements, catalog):
    """Last-resort placement for a failed washer expansion. No clothing certification."""
    scene, replacements = deepcopy(scene), deepcopy(replacements)
    nodes = {n["id"]: n for n in scene["nodes"]}
    edits = []
    for edge in list(scene["edges"]):
        i, dest = edge["from_id"], edge["to_id"]
        if (
            edge["relation_type"] != "INSIDE"
            or nodes.get(dest, {}).get("class_name", "").replace("_", "")
            != "washingmachine"
        ):
            continue
        if not replacements.get(i, {}).get("original", "").startswith("clothes_"):
            continue
        if not any(
            s.startswith(("[PUTBACK]", "[PUTIN]"))
            and REF.findall(s) == [str(i), str(dest)]
            for s in script.splitlines()
        ):
            continue
        if not all(
            any(
                e["from_id"] == obj
                and e["relation_type"] == "INSIDE"
                and e["to_id"] == 1
                for e in scene["edges"]
            )
            for obj in (i, 41, dest)
        ):
            continue
        scene["edges"].remove(edge)
        scene["edges"].append({"from_id": i, "to_id": 41, "relation_type": "ON"})
        edits.extend([["remove_inside", i, dest], ["add", i, 41]])
    # The legacy player cannot place rigid proxy garments on an avatar.
    # Stage them separately for diagnosis only. Preserve every displaced edge.
    for e in list(scene["edges"]):
        i = e["from_id"]
        if (
            e["relation_type"] != "ON"
            or nodes.get(e["to_id"], {}).get("class_name") != "character"
        ):
            continue
        if not replacements.get(i, {}).get("original", "").startswith("clothes_"):
            continue
        if not any(
            s.startswith("[PUTOFF]") and REF.findall(s) == [str(i)]
            for s in script.splitlines()
        ):
            continue
        if nodes.get(105, {}).get("class_name") == "bed" and any(
            a["from_id"] == i and a["relation_type"] == "INSIDE" and a["to_id"] == 67
            for a in scene["edges"]
        ):
            edits.extend([["remove_on", i, e["to_id"]], ["add", i, 105]])
            e["to_id"] = 105
    if edits and "barsoap" in catalog:
        for i, n in nodes.items():
            if (
                i >= 1000
                and n["class_name"] == "soap"
                and any(
                    e["from_id"] == i
                    and e["to_id"] == 1
                    and e["relation_type"] == "INSIDE"
                    for e in scene["edges"]
                )
            ):
                n["class_name"] = "barsoap"
                replacements[i] = {"original": "soap", "proxy": "barsoap"}
                script = re.sub(
                    r"<soap>(?=\s*\((?:\d+\.)?" + str(i) + r"\))", "<barsoap>", script
                )
                if not any(
                    e["from_id"] == i and e["relation_type"] == "ON"
                    for e in scene["edges"]
                ):
                    scene["edges"].append(
                        {"from_id": i, "to_id": 4, "relation_type": "ON"}
                    )
                    edits.append(["add", i, 4])
    return scene, script, replacements, edits


def retain_contents(scene, script, details):
    """Retry only failed cupboard expansions without discarding placeable objects."""
    if not isinstance(details, dict) or not any(
        line.strip().startswith("[OPEN] <cupboard>") for line in script.splitlines()
    ):
        return None
    blocked = {
        name.lower().replace("_", "")
        for key in ("unplaced", "missing_prefabs")
        for name in details.get(key, [])
    }
    referenced = {int(i) for i in REF.findall(script)}
    removed = {
        n["id"]
        for n in scene["nodes"]
        if n["id"] >= 2000
        and n["id"] not in referenced
        and n["class_name"].lower().replace("_", "") in blocked
    }
    if not removed:
        return None
    result = deepcopy(scene)
    result["nodes"] = [n for n in result["nodes"] if n["id"] not in removed]
    result["edges"] = [
        e
        for e in result["edges"]
        if not removed.intersection((e["from_id"], e["to_id"]))
    ]
    return result, sorted(removed)


def drive_plan(script, reset):
    """Use a native approach followed by a measured actuator, never a no-op."""
    nodes = {n["id"]: n for n in reset["nodes"]}
    commands, drives, mapping = [], [], []
    rooms = {k: v for k, v in nodes.items() if v.get("category") == "Rooms"}
    locations = {
        (e["from_id"], e["to_id"])
        for e in reset["edges"]
        if e["relation_type"] == "INSIDE" and e["to_id"] in rooms
    }
    connectors = {
        int(REF.findall(line)[0])
        for line in script
        if line.startswith("[PLUGIN]") and REF.findall(line)
    }
    current_room = None
    for line in script:
        ids = REF.findall(line)
        verb = line.split("]")[0][1:].upper()
        obj = nodes.get(int(ids[0]), {}) if ids else {}
        if verb == "WALK" and ids and int(ids[0]) in rooms:
            current_room = int(ids[0])
        if (
            connectors
            and ids
            and verb in ("WALK", "FIND")
            and (int(ids[0]) in connectors or obj.get("class_name") == "tablelamp")
        ):
            destinations = [b for a, b in locations if a == int(ids[0])]
            if len(destinations) == 1 and destinations[0] != current_room:
                # The player folds a room walk into the next object walk.
                # Preserve a requested room visit at a real local waypoint.
                if (
                    commands
                    and commands[-1].startswith("[WALK]")
                    and int(REF.findall(commands[-1])[0]) in rooms
                ):
                    waypoints = [
                        a
                        for a, b in locations
                        if b == current_room
                        and nodes[a]["class_name"] == "tablelamp"
                        and a >= 1000
                    ]
                    if len(waypoints) == 1:
                        commands.append(f"[WALK] <tablelamp> ({waypoints[0]})")
                current_room = destinations[0]
                commands.append(
                    "[WALK] <{}> ({})".format(
                        rooms[current_room]["class_name"], current_room
                    )
                )
        if (
            verb == "PLUGIN"
            and len(ids) == 1
            and "PLUGGED_OUT" in obj.get("states", [])
            and "HAS_PLUG" in obj.get("properties", [])
        ):
            drive = "plug"
        elif (
            verb == "TURNTO"
            and len(ids) == 1
            and obj.get("class_name") in ("dishwasher", "washingmachine")
        ):
            drive = "face"
        elif (
            verb == "PULL"
            and len(ids) == 1
            and obj.get("class_name") in ("chair", "diningchair", "foodfood", "cereal")
        ):
            drive = "pull"
        else:
            drive = None
        if drive:
            drives.append(f"{len(commands)} {drive} {ids[0]}")
            line = line.replace("[" + verb + "]", "[WALK]", 1)
        mapping.append(len(commands))
        commands.append(line)
    return commands, drives, mapping


def receiver_commands(script, reset, *, garments=False):
    """Use a native insertion only for explicitly modeled interior receivers."""
    nodes = {n["id"]: n for n in reset["nodes"]}
    commands, receipts = [], []
    for index, line in enumerate(script):
        ids = [int(x) for x in REF.findall(line)]
        if len(ids) == 2 and line.startswith("[PUTBACK]"):
            obj, receiver = (nodes.get(i, {}) for i in ids)
            pair = (obj.get("class_name"), receiver.get("class_name"))
            garment = (
                garments
                and pair[0] in ("clothespants", "clothesshirt")
                and pair[1] == "washingmachine"
                and "CAN_OPEN" in receiver.get("properties", ())
            )
            if (
                garment
                or pair
                in {
                    ("napkin", "coffemaker"),
                    ("plate", "cupboard"),
                    ("bowl", "cupboard"),
                }
            ) and "CONTAINERS" in receiver.get("properties", ()):
                receipts.append([index, line, ids[0], ids[1]])
                line = line.replace("[PUTBACK]", "[PUTIN]", 1)
        commands.append(line)
    return commands, receipts
