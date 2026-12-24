from pathlib import Path
import json, hashlib, subprocess
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
root=Path(__file__).parent
split={r['task_id']:s for s in ('behavior','virtualhome') for r in load_eai_dataset(s,max_steps=2)}
assert len(split)==438
(root/'eai_splits.json').write_text(json.dumps(split,indent=2))
paths=['domiknows/embodiedAgent','domiknows/generation','domiknows/graph','test_regr/EmbodiedAgentInterface','test_regr/JointEmbodiedAgentInterface','test_regr/VLABenchAgentInterface']
files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','--',*paths],text=True).splitlines()
hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files if p.endswith('.py') and Path(p).is_file()}
(root/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
print('source files',len(hashes),'split counts', {s:list(split.values()).count(s) for s in set(split.values())})

