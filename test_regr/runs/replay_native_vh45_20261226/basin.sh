set -eu
source activate.sh
stage=$(mktemp -d "$R/validated45_XXXXXX")
echo "$stage"
cd "$stage"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in {1..120}; do test -f ../vh45/rebuild.done && break;sleep 15;done
test -f ../vh45/rebuild.done
cp -r ../vh45/domiknows .
cp ../combined45_nHry8E/calibrated-reconstruction.json .
sha256sum calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh45/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh45/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint|reach) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/combined45_nHry8E/batch/virtualhome/reach" batch/virtualhome/reach
ln -s "$R/vh45/batch/virtualhome/checkpoint" batch/virtualhome/checkpoint
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
from pathlib import Path
import json
p=Path("calibrated-reconstruction.json")
before=json.loads(p.read_text())['profile']
print('772',before['scenes']['772_1'].get('calibrated_trials',{}).keys())
assert '8' not in before['scenes']['429_2'].get('calibrated_trials',{})
build(".",["429_2"])
after=json.loads(p.read_text())['profile']
row=after['scenes']['429_2']['calibrated_trials'].pop('8')
assert row['source']=='checkpoint' and row['measurement']['settled']==9
print('basin',row['trace'],row['measurement']['samples'])
if not after['scenes']['429_2']['calibrated_trials'] and 'calibrated_trials' not in before['scenes']['429_2']:
    del after['scenes']['429_2']['calibrated_trials']
assert before==after
PY
tar -czf release.tgz calibrated-reconstruction.json trial-results.jsonl -C batch/virtualhome/basin 429_2-op8.audit 429_2-op8.repair.json 429_2-op8.graph.gz 429_2-op8.ftaa_script.txt 429_2-op8.json 429_2-op8.tsv.gz
sha256sum release.tgz
