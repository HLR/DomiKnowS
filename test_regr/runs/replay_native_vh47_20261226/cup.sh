set -eu
source activate.sh
stage=$(mktemp -d "$R/cup47_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../gripcheck47_baj17m/. .
cp ../final46_jLYWXk/calibrated-reconstruction.json .
python -u - <<'PY'
from pathlib import Path
import json
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.selection_evidence import same_operations
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid,evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
build(".",["171_2"])
data=json.load(open("calibrated-reconstruction.json"))
Reconstruction(data)
scene=data["profile"]["scenes"]["171_2"]
for i in ("9","13"):
    row=scene["calibrated_trials"][i]
    repair=json.load(open("batch/virtualhome/checkpoint/171_2-op"+i+".repair.json"))
    assert not repair["drives"] and same_operations(row["events"],repair["native_commands"],repair["indices"])
    assert valid(row,scene) and evaluate(row)=={"compatible_pair":True}
    print(row["command"],row["measurement"]["samples"],row["measurement"]["settled"])
PY
mkdir -p receipts
cp batch/virtualhome/checkpoint/171_2-op* receipts/
cp batch/virtualhome/grip/415_1-op4.* receipts/
tar -czf release.tgz receipts calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz
