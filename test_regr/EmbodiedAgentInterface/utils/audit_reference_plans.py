"""Replay EAI references without using them to bind goals or initial states."""

import argparse
from collections import Counter
import json

from ..dataset import load_eai_dataset
from .constraint_compiler import bind_eai_policy
from .evaluate_settings import build_no_training_dfa


def replay(policy, labels, vocabulary):
    state = policy.start_state
    for index, label in enumerate(labels):
        successor = policy.step(state, label)
        if successor is None:
            if policy.adapter.goal.unresolved:
                reason = "unresolved"
            elif policy.base_dfa.step(state.grammar, label) is None:
                reason = "grammar"
            elif policy.adapter.step(state.semantic, label) is None:
                reason = "goal" if label == vocabulary.eos_label else "argument"
            else:
                reason = "world"
            return dict(reason=reason, index=index, token=vocabulary.token_for_label(label))
        state = successor
        if label == vocabulary.eos_label:
            break
    return dict(reason="accepted" if policy.is_accepting(state) else "incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from test_regr.EmbodiedAgentInterface.utils.token_counts import add_token_count_arguments
    add_token_count_arguments(parser)
    parser.add_argument("--max-steps", type=int, help="Token budget including EOS, defaults to longest reference")
    parser.add_argument("--output", help="Write task-level JSON lines")
    parser.add_argument("--behavior-snapshots", help="Initial graph JSONL from replay_behavior_simulator.py")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.max_steps is None:
        args.max_steps = max(row["reference_steps"] for row in load_eai_dataset("all", max_steps=2))
    rows = load_eai_dataset("all", max_steps=args.max_steps)
    if args.behavior_snapshots:
        with open(args.behavior_snapshots, encoding="utf8") as source:
            snapshots = {record["task_id"]: record["behavior_initial_graph"]
                         for record in map(json.loads, source)}
        if not snapshots or snapshots.keys() - {row["task_id"] for row in rows}:
            parser.error("Expected initial snapshots keyed by known task IDs")
        for row in rows:
            if row["task_id"] in snapshots:
                row["behavior_initial_graph"] = snapshots[row["task_id"]]
    template, vocabulary, _, _ = build_no_training_dfa(args, rows)
    results = []
    for row in rows:
        policy = bind_eai_policy(template, vocabulary, row)
        result = replay(policy, row["target_action_labels"].tolist(), vocabulary)
        results.append(dict(task_id=row["task_id"], domain=policy.adapter.goal.domain,
                            simulator_snapshot=policy.adapter.goal.behavior_graph_observed,
                            steps=row["reference_steps"], truncated=row["reference_truncated"], **result))
    print("Token budget including EOS", args.max_steps)
    print(Counter((r["domain"], r["reason"], r["truncated"]) for r in results))
    if args.output:
        with open(args.output, "w", encoding="utf8") as out:
            for record in results:
                print(json.dumps(record), file=out)


if __name__ == "__main__":
    main()
