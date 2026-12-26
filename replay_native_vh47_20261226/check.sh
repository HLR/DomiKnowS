set -eu
source activate.sh
stage=$(mktemp -d "$R/gripcheck47_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh46cal/domiknows .
cp ../final46_jLYWXk/calibrated-reconstruction.json .
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl; do ln -s "$R/vh46cal/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh46cal/batch/virtualhome/"*; do
 case "$(basename "$f")" in grip|checkpoint) continue;;esac
 ln -s "$f" batch/virtualhome/
done
for dir in grip checkpoint;do ln -s "$R/grips47_xbgnVP/batch/virtualhome/isolated30" batch/virtualhome/$dir;done
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
import json
build(".",["415_1","171_2","875_1","181_2","341_1"])
for r in map(json.loads,open('trial-results.jsonl')):
 print(r['plan'],r['index'],r['source'],r.get('reason'),r['passed'],str(r.get('measurement'))[:140])
PY
