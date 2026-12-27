from .assemble import *
from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.JointEmbodiedAgentInterface.transfer.safety.test_planning_measurements import checks
from collections import Counter
import time
while not (here/"instruments.json").exists():time.sleep(2)
data=json.loads((here/"instruments.json").read_text())
results=Counter()
for x in load_planning_examples(here/"replacements"):
    ctx=dict(task=x.task,instruction=x.instruction,entity_table=x.entities,safety_metadata=x.safety_metadata)
    rows=checks(ctx,data.get(x.episode_id),list(x.operation_sequence))
    key=(x.task,tuple((r["rule"],r["status"],tuple(r.get("missing_evidence",[]))) for r in rows))
    results[key]+=1
    if results[key]==1:print(x.episode_id,key)
print(results)

