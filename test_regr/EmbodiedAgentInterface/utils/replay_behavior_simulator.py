"""Run in the upstream EAI/iGibson environment, separate from DomiKnowS.

Input is the task-level audit JSONL and the original BEHAVIOR parquet.
Each task starts in a fresh benchmark environment. Only the pre-action graph
is exported for binding. Simulator results are reported separately.
"""

import argparse
import ast
import json
from pathlib import Path


def simulate(evaluator, task_id, actions):
    env = evaluator(demo_name=task_id, headless=True)
    try:
        initial = env.evolving_graph.action_env.cur_state.get_state_dict(env.task)
        result = env.evaluate_parsed(actions)
        return {
            "task_id": task_id,
            "behavior_initial_graph": initial,
            "executable": result["error_type"]["execution_success"],
            "graph_success": result["goal_rst"]["all_goal_satisfied_graph"],
            "physics_success": result["goal_rst"]["all_goal_satisfied_ig"],
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from behavior_eval.evaluation.action_sequencing.action_sequence_evaluator import ActionSequenceEvaluator

    with args.audit.open(encoding="utf8") as source:
        ids = {r["task_id"] for r in map(json.loads, source)
               if r["domain"] == "igibson" and not r["truncated"] and r["reason"] != "accepted"}
    rows = pq.ParquetFile(str(args.parquet)).read(columns=["task_id", "action_trajectory"]).to_pylist()
    plans = {r["task_id"]: r["action_trajectory"] for r in rows}
    if not ids or ids - plans.keys():
        parser.error("Expected complete rejected BEHAVIOR references present in the supplied parquet")
    with args.output.open("x", encoding="utf8") as out:
        for task_id in sorted(ids):
            actions = plans[task_id]
            if isinstance(actions, str):
                actions = ast.literal_eval(actions)
            record = simulate(ActionSequenceEvaluator, task_id, actions)
            print(json.dumps(record, default=sorted), file=out, flush=True)


if __name__ == "__main__":
    main()
