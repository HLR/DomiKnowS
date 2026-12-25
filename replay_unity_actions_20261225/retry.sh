# Rerun the three complete plans with newly verifiable predecessors.
set -euo pipefail
cd ~/experiments/eai_igibson_replay/vhActionsJ
source ../activate.sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "PID $$"
python - <<'PY'
from pathlib import Path
import json
base=Path("domiknows/embodiedAgent/unity")
p=base/"fixture_trials.py"
src=Path("updated_trials.py").read_text()
s=p.read_text()
a,b="def drive_endpoints(","def separate_lamps("
s=s[:s.index(a)]+src[src.index(a):src.index(b)]+s[s.index(b):]
s=s.replace("def build(folder):","def build(folder, plans=None):").replace('            scene.pop("calibrated_trials", None)','            if plans is not None and k not in plans:continue\n            scene.pop("calibrated_trials", None)')
p.write_text(s)
(base/"live_actions.py").write_text(Path("live_actions.py").read_text())
ledger=Path("trial-results.jsonl")
original=ledger.read_text()
Path("first-trials.jsonl").write_text(original)
Path("first-profile.json").write_bytes(Path("calibrated-reconstruction.json").read_bytes())
rows=[json.loads(line) for line in original.splitlines()]
affected={r["plan"] for r in rows if r.get("reason")=="Unverified calibrated actuator"}
assert affected=={"317_2","1083_2","961_1"},affected
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",affected)
def key(r):return r["plan"],r["index"],r["rule"]
new={key(r):r for r in map(json.loads,ledger.read_text().splitlines())}
assert new.keys()=={key(r) for r in rows if r["plan"] in affected}
for k,r in new.items():print(k,r["passed"],r.get("reason"))
ledger.write_text("".join(json.dumps(new.get(key(r),r))+"\n" for r in rows))
PY
