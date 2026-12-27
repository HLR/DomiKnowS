set -eu
source activate.sh
cd combined47_27n0Yz
pwd
mkdir -p receipts doorway
python - <<'PY'
import json
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid,evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
data=json.load(open("calibrated-reconstruction.json"))
Reconstruction(data)
for r in map(json.loads,open("trial-results.jsonl")):
    s=data["profile"]["scenes"][r["plan"]]
    assert valid(r,s) and evaluate(r) and r['passed']
    print(r["plan"],r["index"],r["source"],evaluate(r))
PY
cp batch/virtualhome/contact/171_2-op* receipts/
cp batch/virtualhome/isolated30/181_2-op10.* receipts/
cp ../door47_pK8cBX/batch/virtualhome/isolated30/181_2-op10.* doorway/
cp ../sweep47_7ay81e/trial-results.jsonl doorway/
for pair in envelope/481_2 reach/826_1-op13 predecessor/961_1 reach/772_1-op17 contact/415_1;do
 cp batch/virtualhome/$pair* receipts/ || true
done
tar -czf release.tgz earlier.jsonl receipts doorway calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz
