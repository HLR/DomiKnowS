set -eu
source activate.sh
stage=$(mktemp -d "$R/shelf46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh46cal/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh46cal/deps" deps
sed -e "s|/vh46cal\"|/$(basename "$stage")\"|" -e '/^ *touch /d' -e 's|jobs="$R/pending294.json"|jobs="$stage/jobs.json"|' ../vh46cal/worker.sh >worker.sh
python - <<'PY'
import json
from pathlib import Path
jobs=[j for j in json.load(open('../pending294.json')) if j['key']=='341_1']
assert len(jobs)==1
json.dump(jobs,open("jobs.json","w"))
p=Path('validate.py')
s=p.read_text()
needle='selection=os.environ.get("VH_SELECTION") == "1",'
if needle in s:s=s.replace(needle,'selection=(os.environ.get("VH_SELECTION") == "1" or os.environ.get("VH_SHELF_VIEW") == "1"),')
assert 'VH_SHELF_VIEW' in s
p.write_text(s)
PY
bash worker.sh 0 --v19
cd batch/virtualhome/reconstructed30
tar -czf ../../../shelf.tgz 341_1.*
cd ../../..
sha256sum shelf.tgz
