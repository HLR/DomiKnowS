set -eu
source activate.sh
stage=$(mktemp -d "$R/sweep47_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../gripcheck47_baj17m/. .
unlink batch/virtualhome/isolated30
ln -s "$R/microwave47_iwPrTq/batch/virtualhome/isolated30" batch/virtualhome/isolated30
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
from domiknows.embodiedAgent.unity.parallel_replay import measure
items=json.load(open("../vh46cal/items.json"))[k]
row,angles=measure((Path("batch/virtualhome"),k,items))
print("records",[(r["index"],r["source"]) for r in row["records"]])
for f,rows in [("coverage.jsonl",[row]),("angles.jsonl",angles)]:
 path=Path(f)
 assert path.is_symlink()
 original=[line for line in path.read_text().splitlines() if json.loads(line)["plan"]!=k]
 path.unlink()
 path.write_text("\n".join(original+list(map(json.dumps,rows)))+"\n")
build(".",[k])
for r in map(json.loads,open("trial-results.jsonl")):print(r['plan'],r['index'],r['source'],r.get('reason'),r['passed'],r.get("measurement",{}).get("avatar_clear"),str(r.get("measurement",{}).get("carried"))[:175])
PY


