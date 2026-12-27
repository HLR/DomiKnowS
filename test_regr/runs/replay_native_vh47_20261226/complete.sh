set -eu
source activate.sh
stage=$(mktemp -d "$R/sweep47_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../gripcheck47_baj17m/. .
unlink batch/virtualhome/grip
ln -s "$R/vh46cal/batch/virtualhome/grip" batch/virtualhome/grip
unlink batch/virtualhome/isolated30
ln -s "$R/sink47_fbggE7/batch/virtualhome/isolated30" batch/virtualhome/isolated30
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
build(".",[k,"171_2"])
from domiknows.embodiedAgent.unity.live_actions import verified_actions
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid,evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.selection_evidence import same_operations
data=json.load(open("calibrated-reconstruction.json"))
Reconstruction(data)
assert set(data["profile"]["scenes"]["181_2"]["calibrated_trials"])=={"5","9","10"}
for r in map(json.loads,open("trial-results.jsonl")):
    plan=r["plan"]
    i=r["index"]
    scene=data["profile"]["scenes"][plan]
    assert valid(r,scene) and evaluate(r) and r["passed"]
    if plan=="181_2" and i in (5,9):continue
    base=Path("batch/virtualhome",r["source"],f"{plan}-op{i}")
    repair=json.load(open(base.with_suffix(".repair.json")))
    if r["source"]=="checkpoint":
        assert not repair["drives"] and same_operations(r["events"],repair["native_commands"],repair["indices"])
    else:
        assert repair["drives"]==["10 live-POUR:9 1001 1000"]
        assert verified_actions(repair["drives"],base.with_suffix(".audit").read_text().splitlines())
        assert r["measurement"]["native_index"]==repair["indices"][i]
    print(plan,i,r["command"],evaluate(r))
PY
mkdir -p receipts doorway
cp batch/virtualhome/checkpoint/171_2-op* receipts/
cp batch/virtualhome/isolated30/181_2-op10.* receipts/
cp ../door47_pK8cBX/batch/virtualhome/isolated30/181_2-op10.* doorway/
cp ../sweep47_7ay81e/trial-results.jsonl doorway/
tar -czf release.tgz receipts doorway calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz

