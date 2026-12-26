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
