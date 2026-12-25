from pathlib import Path
import json
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
p=Path(__file__).parent
pending={r["task_id"]:r["missing"] for r in map(json.loads,(p.parent/"replay_eai_repairs_20261225/final-safe-standalone.jsonl").open()) if r["safety_status"]=="pending"}
rows=[]
for r in load_eai_dataset("behavior",max_steps=135,repaired_references=True):
    k=r["task_id"]
    if k not in pending:continue
    tokens=r["target_action_tokens"][:r["reference_steps"]-1]
    actions=list(zip(tokens[::2],tokens[1::2]))
    rows.append(dict(key=k,missing=pending[k],actions=actions))
rows.sort(key=lambda r:"receiver_can_contain" not in r["missing"])
assert len(rows)==98
(p/"jobs.json").write_text(json.dumps(rows))
