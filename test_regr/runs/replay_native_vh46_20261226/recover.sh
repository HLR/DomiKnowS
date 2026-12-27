set -eu
source activate.sh
stage=$(mktemp -d "$R/final46_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../combined46_IrtgZz/. .
unlink batch/virtualhome/basin
ln -s "$R/vh45/batch/virtualhome/basin" batch/virtualhome/basin
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
import json
build(".",["429_2"])
r=json.loads(open("trial-results.jsonl").read())
print(r['plan'],r['index'],r['source'],r.get("reason"),r.get("recovery"))
assert r['passed'] and r['measurement']['settled']==9
PY
tar -czf release.tgz calibrated-reconstruction.json trial-results.jsonl
sha256sum release.tgz
