"""Replay EAI TrimmedTestScene1 scripts using the VirtualHome 1.0 client.

Reduced or inferred scenes are diagnostics only. Never export their outcomes
as evidence for the original scene.
"""
import re


# Candidate ON edges for underspecified starts, local to this scene/version.
# These are assumptions, not facts extracted from the reference graph.
SUPPORTS = {
    "180_2": [(65, 37)], "259_1": [(65, 227)], "180_1": [(65, 227)],
    "26_1": [(65, 356)], "491_2": [(1000, 41), (1001, 41)],
    "604_2": [(1000, 41)], "113_1": [(1000, 41)],
}


def _name(value):
    return value.lower().replace("_", "")


def _signature(graph):
    nodes = sorted((n["id"], _name(n["class_name"]), sorted(n["states"]))
                   for n in graph["nodes"])
    edges = {(e["from_id"], e["to_id"], e["relation_type"]) for e in graph["edges"]}
    return nodes, edges


def candidates(key, graph, refs, missing):
    nodes = {n["id"]: n for n in graph["nodes"]}
    absent = {i for i, n in nodes.items() if i >= 1000 and _name(n["class_name"]) in missing}
    if not refs <= nodes.keys() or refs & absent:
        return
    background = {i for i in nodes if i >= 2000 and i not in refs}
    seen = set()
    for remove, supports in ((absent, []), (absent | background, []),
                             (absent | background, SUPPORTS.get(key, []))):
        if not remove and not supports:
            continue
        signature = frozenset(remove), tuple(supports)
        if signature in seen:
            continue
        seen.add(signature)
        edges = [e for e in graph["edges"] if not {e["from_id"], e["to_id"]} & remove]
        if any(i not in nodes or j not in nodes or {i, j} & remove or
               any(e["from_id"] == i and e["relation_type"] == "ON" for e in edges)
               for i, j in supports):
            continue
        edges.extend(dict(from_id=i, to_id=j, relation_type="ON") for i, j in supports)
        yield dict(nodes=[n for i, n in nodes.items() if i not in remove], edges=edges), sorted(remove), supports


def replay(client, key, graph, text, *, allow_modified=False, resolver=None):
    from domiknows.embodiedAgent.virtualhome import geometry_report, restore_prefabs
    script = [re.sub(r"\(\d+\.(\d+)\)", r"(\1)", line.strip())
              for line in text.splitlines() if line.strip().startswith("[")]
    refs = {int(i) for line in script for i in re.findall(r"\((\d+)\)", line)}
    if not script or not refs <= {n["id"] for n in graph["nodes"]}:
        raise ValueError("Missing script or reference object")
    result = dict(key=key, status="scene_incomplete", attempts=[])

    def attempt(scene, removed, assumed):
        if not client.reset(0):
            raise RuntimeError("Unity reset failed")
        ok, info = client.expand_scene(scene, random_seed=42, ignore_placing_obstacles=False)
        record = dict(removed=removed, assumed_on=assumed, details=info, expanded=ok)
        result["attempts"].append(record)
        if not ok:
            return False
        success, observed = client.environment_graph()
        record["matched"] = success and _signature(scene) == _signature(observed)
        if not record["matched"]:
            return False
        from domiknows.embodiedAgent.instruments import unity_snapshot
        result["geometry"] = geometry_report(graph, observed, modified=bool(removed or assumed))
        result["telemetry"] = callable(getattr(client, "physics_preflight", None))
        result["snapshot"] = unity_snapshot(observed, modified=bool(removed or assumed))
        result.update(modified=bool(removed or assumed), status="execution_error")
        try:
            ok, msg = client.render_script(
                script, output_folder="/tmp/replay/", processing_time_limit=60,
                skip_execution=False, find_solution=False, gen_vid=False,
                image_synthesis=[], capture_screenshot=False)
            result.update(status="completed" if ok else "unsuccessful", message=msg)
        except Exception as exc:
            result["message"] = str(exc)[:500]
        return True

    if attempt(graph, [], []):
        return result
    if restore_prefabs(client, graph, result["attempts"][0]["details"], resolver):
        if attempt(graph, [], []):
            return result
    if allow_modified:
        details = result["attempts"][0]["details"]
        missing = {_name(n) for n in details.get("missing_prefabs", [])}
        for candidate in candidates(key, graph, refs, missing):
            if attempt(*candidate):
                break
    return result
