import json
from pathlib import Path
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
p=Path(__file__).parent
scores=json.loads((p/'partial_score.json').read_text())
for row in load_eai_dataset("all", max_steps=2):
 key=row["task_id"]
 if scores[key]["decoded"]!=scores[key]["success"]:
  print(key, row["tl_goal"][:240])
