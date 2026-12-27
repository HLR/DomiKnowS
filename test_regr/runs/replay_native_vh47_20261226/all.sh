set -eu
source activate.sh
stage=$(mktemp -d "$R/vh47_all_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vhReceiverD/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vhReceiverD/deps" deps
sed -e "s|/vh45\"|/$(basename "$stage")\"|" -e '/^ *touch /d' -e 's|jobs="$stage/queue.json"|jobs="$stage/jobs.json"|' ../vhReceiverD/worker.sh >worker.sh
grep -Fq "stage=\"\$R/$(basename "$stage")\"" worker.sh || exit 2
grep -Fq 'jobs="$stage/jobs.json"' worker.sh || exit 2
test ! -e "$stage/batch/virtualhome"
python - <<'PY'
import json
from pathlib import Path
jobs=[j for j in json.load(open('../pending294.json')) if j['source']=='vh']
assert len(jobs)==207
json.dump(jobs,open("jobs.json","w"))
p=Path('validate.py')
s=p.read_text()
needle='selection=os.environ.get("VH_SELECTION") == "1",'
if needle in s:s=s.replace(needle,'selection=(os.environ.get("VH_SELECTION") == "1" or os.environ.get("VH_SHELF_VIEW") == "1"),')
assert 'VH_SHELF_VIEW' in s
p.write_text(s)
PY
export VH_SELECTION=1 VH_INTERACTIONS=1
seq 0 11 | xargs -P 8 -I% bash worker.sh % --v19


