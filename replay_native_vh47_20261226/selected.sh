set -eu
source activate.sh
stage=$(mktemp -d "$R/selection47_XXXXXX")
cd "$stage"
pwd
cp -r ../combined47_27n0Yz/. .
unlink batch/virtualhome/reconstructed30
ln -s "$R/vh47route/batch/virtualhome/reconstructed30" batch/virtualhome/reconstructed30
cp ../vh47route/route_selection.py domiknows/embodiedAgent/unity/
python -u - <<'PY'
from pathlib import Path
import json
from domiknows.embodiedAgent.unity.route_selection import measure,choose
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.parallel_replay import measure as coverage
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
root=Path("batch/virtualhome")
key="650_2"
proof=json.load(open("../vh47route/batch/virtualhome/route-selection.json"))
assert choose(proof["original"],proof["alternatives"])==0
selected=measure(root/"reconstructed30",key,[5,12,15,17])
assert selected==proof["alternatives"][0]
path=Path("calibrated-reconstruction.json")
data=json.loads(path.read_text())
scene=data["profile"]["scenes"][key]
assert scene["geometry"]==selected["graph"]
ops=scene["probe"]["operations"]
refs=[dict(plan=key,index=i,pending="True",command=op["command"],rule=op["rule"]) for i,op in ops.items()]
probe=audit(root,refs,json.load(open("scripts13.json")))[key]
assert probe["graph"]==scene["probe"]["graph"] and probe["operations"].keys()==ops.keys()
for i,op in ops.items():
 fresh=[s for s in probe["operations"][i]["sources"] if s["source"]=="reconstructed30"]
 assert not any(s["audit_sha256"]!=selected["audit"] for s in fresh)
 op["sources"]=[s for s in op["sources"] if s["source"]!="reconstructed30"]+fresh
scene.pop("calibrated_trials",None)
data["sha256"]=digest(data["profile"])
path.write_text(json.dumps(data))
items=json.load(open("../vh47cal/items.json"))[key]
row,angles=coverage((root,key,items))
for f,rows in [("coverage.jsonl",[row]),("angles.jsonl",angles)]:
 p=Path(f)
 assert not p.is_symlink()
 original=[line for line in p.read_text().splitlines() if json.loads(line)["plan"]!=key]
 p.write_text("\n".join(original+list(map(json.dumps,rows)))+"\n")
Path("additional.jsonl").write_bytes(Path("trial-results.jsonl").read_bytes())
build(".",[key])
data=json.load(open(path))
Reconstruction(data)
s=data["profile"]["scenes"][key]
for r in map(json.loads,open("trial-results.jsonl")):print(r['plan'],r['index'],r['passed'],r.get("reason"))
for i in ("5","12","15","17"):
 assert s["calibrated_trials"][i]["audit"]==selected["audit"]
PY
cp batch/virtualhome/folded/481_2-op* batch/virtualhome/reconstructed30/650_2.* receipts/
cp ../vh47route/batch/virtualhome/route-selection.json receipts/
tar -czf release.tgz earlier.jsonl additional.jsonl trial-results.jsonl receipts doorway calibrated-reconstruction.json
sha256sum release.tgz

