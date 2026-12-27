"""Cross-check observed scoring separately on each reference goal and initial scene."""
import json
import sys
from pathlib import Path
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
from test_regr.EmbodiedAgentInterface.observed_reward import prepare_observed_eai_goal, score_observed_eai_goal
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

root = Path(__file__).parent
partial = "--partial" in sys.argv
output = "partial_score.json" if partial else "score.json"
world = build_eai_world_graph("execution_scoring", include_default_constraints=True)
reference = {r["task_id"]:r["reason"] for r in map(json.loads, (root.parent / "replay_execution" / "standaloneeai_final.jsonl").read_text().splitlines())}
steps = max(row["reference_steps"] for row in load_eai_dataset("all", max_steps=2))
results = {}
for i,row in enumerate(load_eai_dataset("all", max_steps=steps),1):
    task = row["task_id"]
    if partial:
        from test_regr.EmbodiedAgentInterface.observed_reward import BINARY_FLUENTS
        row = dict(row, closed_world_predicates=BINARY_FLUENTS)
    goal = prepare_observed_eai_goal(row, world_bundle=world)
    score = score_observed_eai_goal(row["target_action_tokens"], goal, world_bundle=world)
    results[task] = dict(success=score["is_success"], recall=score["recall"], decoded=reference[task]=="accepted")
    if i % 100 == 0:
        print(i, sum(x["success"] for x in results.values()))
assert results.keys() == reference.keys()
(root/output).write_text(json.dumps(results,indent=2))
print(len(results), sum(x["success"] for x in results.values()),
      sum(x["success"] != x["decoded"] for x in results.values()))
