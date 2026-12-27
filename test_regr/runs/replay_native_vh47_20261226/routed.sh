set -eu
source activate.sh
stage=$(mktemp -d "$R/verified47_XXXXXX")
echo "$stage"
cd "$stage"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..260}; do test -f ../vh47route/rebuild.done || test -f ../vh47route/compare.done && break;sleep 15;done
test -f ../vh47route/rebuild.done || test -f ../vh47route/compare.done
cp -r ../vh47route/domiknows .
cp ../vh47route/calibrated-reconstruction.json .
sha256sum calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh47route/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh47route/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint|reach) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/stance45_7kP2Lr/center/batch/virtualhome/isolated30" batch/virtualhome/checkpoint

mkdir batch/virtualhome/reach
for f in "$R/vh47route/batch/virtualhome/reach/"*; do
    case "$(basename "$f")" in 772_1-op17.*) continue;; esac
    ln -s "$f" batch/virtualhome/reach/
done
ln -s "$R/pose44_c4W6Fr/40/batch/virtualhome/isolated30/"772_1-op17.* batch/virtualhome/reach/
python -u - <<'PY'
from pathlib import Path
import json,re
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.session import digest
p=Path("calibrated-reconstruction.json")
data=json.loads(p.read_text())
scenes=data['profile']['scenes']
refs=[]
for k,i in ([] if '17' in scenes['772_1'].get('calibrated_trials',{}) else [('772_1','17')]):
    op=scenes[k]["probe"]["operations"][i]
    refs.append(dict(plan=k,index=i,pending='True',command=op['command'],rule=op['rule']))
probes=audit(Path("batch/virtualhome"),refs,json.loads(Path("scripts13.json").read_text()))
for plan,probe in probes.items():
    orig=scenes[plan]["probe"]
    assert orig["graph"]==probe["graph"]
    for i,op in probe["operations"].items():
        sources=orig["operations"][i]["sources"]
        new=[x for x in op["sources"] if x["source"]=="reach" and x["reset"]==scenes[plan]["geometry"]]
        print(plan,i,len(new),flush=True)
        assert len(new)==1
        sources[:]=[x for x in sources if x["source"]!="reach"]
        sources.extend(new)
data["sha256"]=digest(data["profile"])
p.write_text(json.dumps(data))
plans=list(probes)
if "9" not in scenes["26_1"].get("calibrated_trials",{}):
    plans.append("26_1")
print(plans,flush=True)
if plans:build(".",plans)
else:Path("trial-results.jsonl").write_text("")
PY
sha256sum calibrated-reconstruction.json
python - <<'PY'
import json
rows=list(map(json.loads,open("trial-results.jsonl")))
for r in rows:print(r['index'],r['passed'],r.get('reason'),(r.get('measurement') or {}).get('blocker'))
scenes=json.load(open('calibrated-reconstruction.json'))['profile']['scenes']
for k,ids in [('772_1','17 18 21 24'),('26_1','9')]:
 assert set(ids.split())<=set(scenes[k]['calibrated_trials'])
PY


cp trial-results.jsonl earlier.jsonl
unlink batch/virtualhome/basin
ln -s "$R/vh45/batch/virtualhome/basin" batch/virtualhome/basin
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
import json
s=json.load(open("calibrated-reconstruction.json"))["profile"]["scenes"]
if "8" not in s["429_2"].get("calibrated_trials",{}):
    build(".",["429_2"])
    r=json.loads(open("trial-results.jsonl").read())
    assert r['passed'] and r['measurement']['settled']==9
    with open("earlier.jsonl","a") as out: print(json.dumps(r),file=out)
PY
unlink batch/virtualhome/checkpoint
ln -s "$R/grips47_xbgnVP/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
unlink batch/virtualhome/isolated30
ln -s "$R/sink47_fbggE7/batch/virtualhome/isolated30" batch/virtualhome/isolated30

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
prior=op["sources"]
fresh=probe["operations"]["10"]["sources"]
assert not any(s["contact_samples"] for s in prior)
op["sources"]=[s for s in prior if s["source"]!="isolated30"]+[s for s in fresh if s["source"]=="isolated30"]
for s in op["sources"]:print(s["source"],s["reset"]==scene["geometry"],list(s)[:10])
data["sha256"]=digest(data["profile"])
p.write_text(json.dumps(data))
from domiknows.embodiedAgent.unity.parallel_replay import measure
items=json.load(open("../vh47route/items.json"))[k]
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
    if r["source"]=="contact":
        assert not repair["drives"] and same_operations(r["events"]+[[r["action"],[r["destination"],r["subject"]]]],repair["native_commands"],repair["indices"])
    elif r["source"]=="checkpoint":
        assert not repair["drives"] and same_operations(r["events"],repair["native_commands"],repair["indices"])
    else:
        assert repair["drives"]==["10 live-POUR:9 1001 1000"]
        assert verified_actions(repair["drives"],base.with_suffix(".audit").read_text().splitlines())
        assert r["measurement"]["native_index"]==repair["indices"][i]
    print(plan,i,r["command"],evaluate(r))
PY
mkdir -p receipts doorway
cp batch/virtualhome/contact/171_2-op* batch/virtualhome/folded/481_2-op* batch/virtualhome/reach/826_1-op13.* batch/virtualhome/predecessor/961_1-op14.* batch/virtualhome/reach/772_1-op17.* batch/virtualhome/contact/415_1-op4.* receipts/
cp batch/virtualhome/reconstructed30/650_2.* receipts/
cp ../vh47route/batch/virtualhome/route-selection.json receipts/
cp batch/virtualhome/isolated30/181_2-op10.* receipts/
cp ../door47_pK8cBX/batch/virtualhome/isolated30/181_2-op10.* doorway/
cp ../sweep47_7ay81e/trial-results.jsonl doorway/
tar -czf release.tgz earlier.jsonl receipts doorway calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz


