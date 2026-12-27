set -eu
source activate.sh
stage=$(mktemp -d "$R/combined46_XXXXXX")
echo "$stage"
cd "$stage"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..120}; do test -f ../vh46cal/rebuild.done && break;sleep 15;done
test -f ../vh46cal/rebuild.done
cp -r ../vh46cal/domiknows .
cp ../vh46cal/calibrated-reconstruction.json .
sha256sum calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh46cal/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh46cal/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint|reach) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/stance45_7kP2Lr/center/batch/virtualhome/isolated30" batch/virtualhome/checkpoint

mkdir batch/virtualhome/reach
for f in "$R/vh46cal/batch/virtualhome/reach/"*; do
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
build(".",plans)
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

tar -czf release.tgz calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz
