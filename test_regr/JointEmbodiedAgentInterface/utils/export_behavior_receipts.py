"""Export observations from the official BEHAVIOR/iGibson-backed EAI graph evaluator."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

from .export_virtualhome_receipts import write_receipt


def _facts(state, task, entities, placement):
    graph = state.get_state_dict(task)
    held = {hand.split("_", 1)[0]: value for hand, value in state.robot_inventory.items()}
    result = {"positive": [], "negative": []}
    for entity in entities:
        node = graph["nodes"].get(entity)
        if node and "open" in node["properties"]:
            opened = "open" in node["states"]
            result["positive" if opened else "negative"].append(["open", entity])
            result["negative" if opened else "positive"].append(["closed", entity])
        if entity in graph["nodes"]:
            result["positive" if entity in held.values() else "negative"].append(["held_object", entity])
    if placement:
        relation, source, destination = placement
        if source in graph["nodes"] and destination in graph["nodes"]:
            present = any((edge["relation"], edge["from_name"], edge["to_name"]) == placement
                          for edge in graph["edges"])
            result["positive" if present else "negative"].append([relation, source, destination])
    return result, held


def _binding(action, objects, inventory):
    name = action.lower()
    if len(objects) != 1:
        return None
    if name in {"open", "close"}:
        return "articulation", objects, None
    if name in {"left_grasp", "right_grasp"}:
        return "grasp", objects, None
    if name in {"left_place_inside", "right_place_inside", "left_place_ontop", "right_place_ontop"}:
        hand, _, relation = name.split("_")
        source = inventory[f"{hand}_hand"]
        if source is not None:
            return "placement", [source, *objects], (relation, source, objects[0])
    return None


def collect_behavior(cases):
    from behavior_eval.evaluation.action_sequencing.action_sequence_evaluator import ActionSequenceEvaluator
    from behavior_eval.evolving_graph.eval_evolving_graph_env import EvalActions

    rows = []
    for case in cases:
        evaluator = ActionSequenceEvaluator(demo_name=case["id"])
        try:
            graph = evaluator.evolving_graph
            commands = case["actions"]
            for step, command in enumerate(commands):
                action = command["action"].upper()
                objects = [name.strip() for name in command["object"].split(",")]
                if action not in EvalActions.__members__ or EvalActions[action].value not in graph.control_function:
                    raise ValueError(f"{case['id']} step {step}: upstream BEHAVIOR graph cannot execute {action}")
                if any(name not in graph.obj_name_to_obj for name in objects):
                    raise ValueError(f"{case['id']} step {step}: unrecognized BEHAVIOR object in {objects}")
                state = graph.action_env.cur_state
                binding = _binding(action, objects, state.robot_inventory)
                if binding:
                    family, arguments, placement = binding
                    before, held = _facts(state, evaluator.task, arguments, placement)
                success, error = graph.eval_subgoal_apply_action(action, command["object"])
                if binding:
                    confirmed = not success and bool(set(error.error_type) & {
                        "ErrorType.WRONG_TEMPORAL_ORDER", "ErrorType.MISSING_STEP", "ErrorType.AFFORDANCE_ERROR",
                    })
                    after = (_facts(graph.action_env.cur_state, evaluator.task, arguments, placement)[0]
                             if success else {"positive": [], "negative": []})
                    rows.append({"episode_id": f"behavior:{case['id']}", "group": case["group"], "task": case["id"],
                                 "step_id": step, "family": family, "action": action.lower(), "arguments": arguments,
                                 "native_arguments": objects, "before": before, "after": after,
                                 "outcome": "applied" if success else "precondition_rejected" if confirmed else "unknown",
                                 "confirmed_precondition": confirmed,
                                 "context": {"planning_facts": {"initial_state": {"held": held}}}})
                if not success:
                    break
        finally:
            evaluator.close()
    return {"source": "independent-replay", "provenance": f"official eai-eval {version('eai-eval')} BEHAVIOR graph evaluator",
            "transitions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="JSON array of BEHAVIOR demo IDs, scene groups and actions")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases or any(not row["group"] or not row["actions"] for row in cases):
        parser.error("provide independently grouped cases with action sequences")
    if len({row["id"] for row in cases}) != len(cases):
        parser.error("duplicate BEHAVIOR demo ID")
    write_receipt(collect_behavior(cases), args.output)


if __name__ == "__main__":
    main()
