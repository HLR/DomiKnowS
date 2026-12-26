set -eu
source activate.sh
stage=$(mktemp -d "$R/debug45_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../assay45_Hdw0LF/stock/. .
python - <<'PY'
from pathlib import Path
p=Path('domiknows/embodiedAgent/unity/loading.py')
s=p.read_text().replace('            result["blocked_sample"] = samples','''            print("hit", samples, pose[:3],p.getAABB(o),hits[0][5:9], [list(pt[:3]) for pt in route],flush=True)
            result["blocked_sample"] = samples''')
p.write_text(s)
PY
python -u check.py >hits
head -3 hits
wc -l hits

