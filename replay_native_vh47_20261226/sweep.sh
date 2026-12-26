set -eu
source activate.sh
stage=$(mktemp -d "$R/sweep47_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../gripcheck47_baj17m/. .
unlink batch/virtualhome/isolated30
ln -s "$R/grips47_xbgnVP/batch/virtualhome/isolated30" batch/virtualhome/isolated30
cp ../final46_jLYWXk/calibrated-reconstruction.json .
python -u - <<'PY'
from pathlib import Path
import json
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.session import digest
p=Path("calibrated-reconstruction.json")
data=json.loads(p.read_text())
k="181_2"
scene=data["profile"]["scenes"][k]
op=scene["probe"]["operations"]["10"]
refs=[dict(plan=k,index="10",pending="True",command=op["command"],rule=op["rule"])]
probe=audit(Path("batch/virtualhome"),refs,json.load(open("scripts13.json")))[k]
assert scene["probe"]["graph"]==probe["graph"]
op["sources"]=probe["operations"]["10"]["sources"]
for s in op["sources"]:print(s["source"],s["reset"]==scene["geometry"],list(s)[:10])
data["sha256"]=digest(data["profile"])
p.write_text(json.dumps(data))
build(".",[k,"171_2"])
for r in map(json.loads,open("trial-results.jsonl")):print(r['plan'],r['index'],r['source'],r.get('reason'),r['passed'],str(r.get('measurement'))[:140])
PY
