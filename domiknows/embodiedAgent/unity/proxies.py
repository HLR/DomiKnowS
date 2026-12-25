"""Versioned shape substitutions for disposable VirtualHome simulations only."""
from copy import deepcopy
import re

SHAPES = dict(floorlamp="tablelamp", coffeefilter="napkin", groundcoffee="cereal",
              headset="glasses", sheets="towel", button="remotecontrol", dishrack="papertray",
              foodegg="lemon", laptop="pc", dvdplayer="amplifier", mail="paper",
              musicstand="standingmirror", clothesdress="clothesshirt", bookmark="notes",
              clothesunderwear="clothespants", foodcheese="breadslice", laundrydetergent="dishwashingliquid",
              clothesjacket="clothesshirt", pasta="cereal", homework="paper", electricaloutlet="powersocket")


def substitute(graph, script, missing, catalog, *, shapes=SHAPES):
    normalize = lambda name: name.lower().replace("_", "")
    absent = {normalize(n) for n in missing}
    refs = {int(i) for i in re.findall(r"\((?:\d+\.)?(\d+)\)", script)}
    scene = deepcopy(graph)
    changes = {}
    for node in scene["nodes"]:
        key, name = node["id"], normalize(node["class_name"])
        if key < 1000 or key not in refs or name not in absent:
            continue
        shape = shapes.get(name)
        if shape and shape in catalog:
            changes[key] = {"original": node["class_name"], "proxy": shape}
            node["class_name"] = shape
    def rename(match):
        key = int(match[3])
        if key not in changes:
            return match[0]
        return "<"+changes[key]["proxy"]+">"+match[2]
    text = re.sub(r"<([^>]+)>(\s*\((?:\d+\.)?(\d+)\))", rename, script)
    return scene, text, changes


def repair(graph, script, missing, catalog):
    """Alternative supports for the TrimmedTestScene1 reconstruction only."""
    shapes = dict(SHAPES, musicstand="book", electricaloutlet="remotecontrol")
    scene, text, changes = substitute(graph, script, missing, catalog, shapes=shapes)
    nodes = {n["id"]:n for n in scene["nodes"]}
    edges = scene["edges"]
    edits = []
    def name(i):
        return nodes[i]["class_name"].lower().replace("_","")
    def relation(i, kind):
        return [e["to_id"] for e in edges if e["from_id"]==i and e["relation_type"]==kind]
    for i, node in nodes.items():
        rooms = relation(i,"INSIDE")
        for j in relation(i,"ON"):
            if name(i)=="washingmachine" and name(j)=="basketforclothes":
                edges.remove(next(e for e in edges if e["from_id"]==i and e["to_id"]==j
                                  and e["relation_type"]=="ON"))
                edits.append(["remove",i,j])
        if relation(i,"ON"):
            continue
        target = None
        if name(i)=="character" and "SITTING" in node["states"] and 319 in rooms:
            target = 356
        if i>=1000 and name(i)=="plate" and 1 in rooms:
            target = 4
        if i in changes and changes[i]["original"] in ("music_stand","electrical_outlet") and 319 in rooms:
            target = 357
        if i>=1000 and name(i)=="chair" and 201 in rooms and "diningchair" in catalog:
            changes[i] = dict(original=node["class_name"],proxy="diningchair")
            node["class_name"]="diningchair"
            text = re.sub(r"<chair>(?=\s*\((?:\d+\.)?"+str(i)+r"\))", "<diningchair>",text)
        if target in nodes and set(rooms).intersection(relation(target,"INSIDE")):
            edges.append(dict(from_id=i,to_id=target,relation_type="ON"))
            edits.append(["add",i,target])
    return scene, text, changes, edits

def recover_supports(graph, script, changes, catalog, *, native_clothes=False):
    """Diagnostic fallback for failed expansion. Keep room and object IDs."""
    scene = deepcopy(graph)
    nodes = {n["id"]: n for n in scene["nodes"]}
    edits, replacements = [], deepcopy(changes)
    for i, node in nodes.items():
        if i < 1000 or i >= 2000:
            continue
        name = node["class_name"].replace("_", "").lower()
        edges = [e for e in scene["edges"] if e["from_id"] == i]
        rooms = {e["to_id"] for e in edges if e["relation_type"] == "INSIDE"}
        # These stand-ins only locate an interaction. They cannot establish
        # hand articulation, fluid capacity, or wearable compatibility.
        proxy = {"handsboth":"washingsponge", "water":"bottlewater",
                 "chair":"diningchair", "clothesshirt":"clothespile"}.get(name)
        if name in {"clothesshirt","clothespants"} and (1 in rooms or 67 in rooms):
            # A matching shirt or trousers must keep its own mesh for a
            # material-dependent load. A missing dress cannot become a shirt.
            proxy = None if native_clothes and i not in changes and name in catalog else "napkin"
        if name=="keyboard" and 1 in rooms:
            proxy = "remotecontrol"
        if proxy in catalog and (1 in rooms or 67 in rooms):
            replacements[i] = dict(original=changes.get(i,{}).get("original",node["class_name"]),proxy=proxy)
            node["class_name"] = proxy
            script = re.sub(r"<[^>]+>(?=\s*\((?:\d+\.)?"+str(i)+r"\))", "<"+proxy+">", script)
        if any(e["relation_type"]=="ON" for e in edges):
            continue
        target = None
        if rooms == {1}:
            if name in {"washingmachine","chair","keyboard"}:
                target = 4
            elif name in {"computer","keyboard","water","handsboth","soap","towel","dishwashingliquid"}:
                target = 41
        if rooms == {67} and name in {"clothesshirt","clothespants","towel"}:
            target = 105
        if target in nodes and any(e["from_id"]==target and e["relation_type"]=="INSIDE"
                                   and e["to_id"] in rooms for e in scene["edges"]):
            scene["edges"].append(dict(from_id=i,to_id=target,relation_type="ON"))
            edits.append(["add",i,target])
    return scene, script, replacements, edits
