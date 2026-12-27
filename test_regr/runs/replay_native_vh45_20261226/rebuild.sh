set -eu
source activate.sh
stage=$(mktemp -d "$R/final45_XXXXXX")
echo "$stage"
cd "$stage"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..120}; do test -f ../vh45/rebuild.done && break;sleep 15;done
test -f ../vh45/rebuild.done
cp -r ../vh45/domiknows .
cp ../vh45/calibrated-reconstruction.json .
sha256sum calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh45/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh45/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/stance45_7kP2Lr/center/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
from pathlib import Path
import json
p=Path("calibrated-reconstruction.json")
before=json.loads(p.read_text())['profile']
print('772',before['scenes']['772_1'].get('calibrated_trials',{}).keys())
assert '9' not in before['scenes']['26_1'].get('calibrated_trials',{})
build(".",["26_1"])
after=json.loads(p.read_text())['profile']
row=after['scenes']['26_1']['calibrated_trials'].pop('9')
assert row['source']=='checkpoint' and row['measurement']['settled']==9
print('cup',row['trace'],row['measurement']['samples'])
if not after['scenes']['26_1']['calibrated_trials'] and 'calibrated_trials' not in before['scenes']['26_1']:
    del after['scenes']['26_1']['calibrated_trials']
assert before==after
PY
tar -czf release.tgz calibrated-reconstruction.json trial-results.jsonl -C batch/virtualhome/checkpoint 26_1-op9.audit 26_1-op9.repair.json 26_1-op9.graph.gz 26_1-op9.ftaa_script.txt 26_1-op9.json 26_1-op9.tsv.gz
sha256sum release.tgz
