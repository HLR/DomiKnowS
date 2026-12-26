set -eu
source activate.sh
stage=$(mktemp -d "$R/vh47_pending_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh46cal/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh46cal/deps" deps
sed -e "s|/vh46cal\"|/$(basename "$stage")\"|" -e '/^ *touch /d' -e 's|jobs="$R/pending294.json"|jobs="$stage/jobs.json"|' ../vh46cal/worker.sh >worker.sh
python - <<'PY'
import json
from pathlib import Path
jobs=[j for j in json.load(open('../pending294.json')) if j['key'] in ["27_2","417_1","850_1","954_2","481_2","699_1","323_2","670_2","190_1","201_1","223_2","327_2","383_1","417_2","487_1","650_2","783_1","815_2","826_1","856_1","911_1","509_2","875_1","415_1","171_2","181_2","341_1","617_2","896_2","1083_2","392_2","755_2","183_2","229_1","310_2","721_2","764_2","31_1","553_2","961_1","988_1"]]
assert len(jobs)==41
json.dump(jobs,open("jobs.json","w"))
p=Path('validate.py')
s=p.read_text()
needle='selection=os.environ.get("VH_SELECTION") == "1",'
if needle in s:s=s.replace(needle,'selection=(os.environ.get("VH_SELECTION") == "1" or os.environ.get("VH_SHELF_VIEW") == "1"),')
assert 'VH_SHELF_VIEW' in s
p.write_text(s)
PY
seq 0 11 | xargs -P 8 -I% bash worker.sh % --v19
