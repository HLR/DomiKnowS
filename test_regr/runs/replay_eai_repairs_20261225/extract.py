from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
import json
from pathlib import Path
root=Path(__file__).parent
ids={r["task_id"] for r in map(json.loads,(root.parent/"replay_document_bindings_20261225/safe-standalone.jsonl").open()) if "task_id" in r and not r["selected"]}
data={}
for r in load_eai_dataset("all",max_steps=135):
    if r['task_id'] in ids:
        d={k:r[k] for k in ('tl_goal','natural_language_description','transition_model','target_action_tokens','task_id','task_name','behavior_initial_graph','original_goal') if k in r}
        d['tokens']=d['target_action_tokens'][:r['reference_steps']-1]
        data[r['task_id']]=d
        print(len(data),r["task_name"],r["tl_goal"][:300], ' '.join(d["tokens"]))
(root/'cases.json').write_text(json.dumps(data,default=str))
