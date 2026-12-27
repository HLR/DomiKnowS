set -euo pipefail
cd ~/experiments/eai_igibson_replay/vhActionsJ
source ../activate.sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "PID $$"
cp live_actions.py reconstruction.py domiknows/embodiedAgent/unity/
cp calibrated-reconstruction.json pre-window.json
cp trial-results.jsonl pre-window.jsonl
cp probes.json pre-probes.json
python fixture_evidence.py batch/virtualhome prior.csv scripts13.json > probes.json
python - <<'PY'
import json
from pathlib import Path
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.session import digest
old,new=[json.load(open(name)) for name in ("pre-probes.json","probes.json")]
affected={k for k in old if old[k]!=new[k]}
print(affected)
assert affected and affected <= {"317_2","1083_2","961_1"}
data=json.load(open("pre-window.json"))
Reconstruction(data)
for k in affected:
    scene=data["profile"]["scenes"][k]
    assert scene["probe"]==old[k]
    scene["probe"]=new[k]
    scene.pop("calibrated_trials",None)
data["sha256"]=digest(data["profile"])
Reconstruction(data)
Path("calibrated-reconstruction.json").write_text(json.dumps(data))
build(".",affected)
def key(r):return r["plan"],r["index"],r["rule"]
rows=list(map(json.loads,open("pre-window.jsonl")))
ledger=Path("trial-results.jsonl")
updated={key(r):r for r in map(json.loads,ledger.read_text().splitlines())}
assert updated.keys()=={key(r) for r in rows if r["plan"] in affected}
for k,r in updated.items():print(k,r["passed"],r.get("reason"))
ledger.write_text("".join(json.dumps(updated.get(key(r),r))+"\n" for r in rows))
PY
