set -eu
source activate.sh
stage=$(mktemp -d "$R/combined45_XXXXXX")
echo "$stage"
cd "$stage"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..120}; do test -f ../vh45/rebuild.done && break;sleep 15;done
test -f ../vh45/rebuild.done
cp -r ../vh45/domiknows .
cp ../final45_hREsRW/calibrated-reconstruction.json .
sha256sum calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh45/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh45/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint|reach) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/stance45_7kP2Lr/center/batch/virtualhome/isolated30" batch/virtualhome/checkpoint

mkdir batch/virtualhome/reach
for f in "$R/vh45/batch/virtualhome/reach/"*; do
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
for k,i in [('772_1','17')]:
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
build(".",list(probes))
PY
sha256sum calibrated-reconstruction.json
python - <<'PY'
import json
rows=list(map(json.loads,open("trial-results.jsonl")))
for r in rows:print(r['index'],r['passed'],r.get('reason'),(r.get('measurement') or {}).get('blocker'))
assert len(rows)==8 and all(r['passed'] for r in rows)
PY

tar -chzf release.tgz calibrated-reconstruction.json trial-results.jsonl -C batch/virtualhome/reach 772_1-op17.audit 772_1-op17.repair.json 772_1-op17.graph.gz 772_1-op17.ftaa_script.txt 772_1-op17.json 772_1-op17.tsv.gz
sha256sum release.tgz

