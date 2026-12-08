"""Export independent symbolic transitions from the upstream EAI evaluator."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path


FAMILIES = {"open": "articulation", "close": "articulation", "grab": "grasp",
            "putin": "placement", "putback": "placement"}


def _entity(node):
    return f"{node['class_name'].replace(' ', '_').lower()}_{node['id']}"


def _graph_facts(graph, node_ids, relation=None):
    nodes = {node["id"]: node for node in graph["nodes"]}
    yes, no = set(), set()
    for node_id in node_ids:
        node = nodes[node_id]
        name = _entity(node)
        states = set(node.get("states", ()))
        if ("OPEN" in states) != ("CLOSED" in states):
            (yes if "OPEN" in states else no).add(("open", name))
            (yes if "CLOSED" in states else no).add(("closed", name))
        properties = node.get("properties")
        if properties is not None:
            for native, fact in (("CAN_OPEN", "openable"), ("GRABBABLE", "graspable")):
                (yes if native in properties else no).add((fact, name))
    holding = {}
    actor_ids = {key for key, node in nodes.items() if node["class_name"] == "character"}
    for edge in graph["edges"]:
        src, dst, kind = edge["from_id"], edge["to_id"], edge["relation_type"]
        if src in actor_ids and dst in nodes and kind in {"HOLDS_LH", "HOLDS_RH"}:
            hand = "left" if kind == "HOLDS_LH" else "right"
            if hand in holding:
                raise ValueError(f"ambiguous VirtualHome {hand} holding")
            holding[hand] = _entity(nodes[dst])
    if len(actor_ids) == 1:
        for hand, native in (("left", "holds_lh"), ("right", "holds_rh")):
            if hand in holding and holding[hand] in {_entity(nodes[key]) for key in node_ids}:
                yes.add((native, "character", holding[hand]))
    if relation is not None:
        kind, subject, destination = relation
        native = {"inside": "INSIDE", "ontop": "ON"}[kind]
        fact = (kind, _entity(nodes[subject]), _entity(nodes[destination]))
        edges = {(edge["relation_type"], edge["from_id"], edge["to_id"]) for edge in graph["edges"]}
        (yes if (native, subject, destination) in edges else no).add(fact)
    return {"positive": sorted(yes), "negative": sorted(no)}, holding


def _transition(line, before, after):
    action = line.action.name.lower()
    if action not in FAMILIES:
        return None
    native_ids = tuple(param.instance for param in line.parameters)
    nodes = {node["id"]: node for node in before["nodes"]}
    if len(native_ids) != (2 if FAMILIES[action] == "placement" else 1) or any(key not in nodes for key in native_ids):
        return None
    arguments = [_entity(nodes[key]) for key in native_ids]
    relation = None
    native_arguments = arguments
    if FAMILIES[action] == "placement":
        relation = ("inside" if action == "putin" else "ontop", *native_ids)
        native_arguments = arguments[-1:]
    prior, holding = _graph_facts(before, native_ids, relation)
    following = _graph_facts(after, native_ids, relation)[0] if after is not None else {"positive": [], "negative": []}
    properties = {}
    for value, signed in ((True, prior["positive"]), (False, prior["negative"])):
        for fact in signed:
            if fact[0] in {"openable", "graspable"}:
                properties.setdefault(fact[1], {})[fact[0]] = value
    return {"action": action, "arguments": arguments, "native_arguments": native_arguments,
            "family": FAMILIES[action], "before": prior, "after": following,
            "context": {"planning_facts": {"initial_state": {"held": holding}, "entity_properties": properties}}}


def collect_virtualhome(dataset, cases):
    from virtualhome_eval.simulation.evolving_graph.environment import EnvironmentGraph
    from virtualhome_eval.simulation.evolving_graph.eval_utils import extract_script, reformat_actions
    from virtualhome_eval.simulation.evolving_graph.execution import ScriptExecutor
    from virtualhome_eval.simulation.evolving_graph.scripts import read_script_from_list_string
    from virtualhome_eval.simulation.evolving_graph.utils import load_name_equivalence

    rows = []
    names = load_name_equivalence()
    for case in cases:
        identifier, group = case["id"], case["group"]
        scene = case.get("scene", 1)
        step_offset = case.get("step_offset", 0)
        if type(step_offset) is not int or step_offset < 0:
            raise ValueError("step_offset must be a nonnegative integer")
        paths = Path(f"TrimmedTestScene{scene}_graph") / "results_intentions_march-13-18" / f"file{identifier}"
        graph_path = dataset / "init_and_final_graphs" / paths.with_suffix(".json")
        script_path = dataset / "executable_programs" / paths.with_suffix(".txt")
        content = graph_path.read_bytes()
        graph = json.loads(content)["init_graph"]
        commands = case.get("commands")
        if commands is None:
            commands = reformat_actions(extract_script(script_path)[2])[0]
        script = read_script_from_list_string(commands)
        executor = ScriptExecutor(EnvironmentGraph(graph), names)
        executor.info.eval_mode = True
        success, _, states = executor.execute(script)
        for index, (operation, before) in enumerate(zip(script, states)):
            after = states[index + 1] if index + 1 < len(states) else None
            row = _transition(operation, before, after)
            if row is None:
                continue
            # Reset classification to unknown unless the failing step exposes
            # an explicit unmet condition from the independent executor.
            closed_container = (row["action"] == "putin"
                                and ("open", row["arguments"][-1]) in row["before"]["negative"]
                                and ("openable", row["arguments"][-1]) in row["before"]["positive"])
            rejected = not success and after is None and (
                bool(executor.info.missing_preconds) or (closed_container and executor.info.get_error_type() == 2)
            )
            outcome = "applied" if after is not None else "precondition_rejected" if rejected else "unknown"
            rows.append({**row, "episode_id": f"virtualhome:{scene}:{identifier}", "group": group,
                         "step_id": step_offset + index, "trial": case.get("trial", "reference"),
                         "task": identifier, "outcome": outcome,
                         "confirmed_precondition": rejected, "scene_sha256": sha256(content).hexdigest()})
    if len({(row["episode_id"], row["step_id"]) for row in rows}) != len(rows):
        raise ValueError("VirtualHome trials for one episode must use disjoint step offsets")
    return {"source": "independent-replay", "provenance": f"official eai-eval {version('eai-eval')} VirtualHome executor",
            "transitions": rows}


def write_receipt(document, output):
    if not document["transitions"]:
        raise ValueError("the requested cases produced no managed transitions")
    payload = json.dumps(document, indent=2, sort_keys=True).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    print(json.dumps({"path": str(output), "sha256": sha256(payload).hexdigest(),
                      "outcomes": Counter(row["outcome"] for row in document["transitions"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path, help="JSON array of case IDs and frozen scene groups")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases or any(not item["group"] for item in cases):
        parser.error("provide independently grouped cases")
    if len({(item.get("scene", 1), item["id"], item.get("trial", "reference")) for item in cases}) != len(cases):
        parser.error("duplicate scene, case and trial ID")
    write_receipt(collect_virtualhome(args.dataset, cases), args.output)


if __name__ == "__main__":
    main()
