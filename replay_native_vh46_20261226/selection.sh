set -eu
source activate.sh
stage=$(mktemp -d "$R/selection46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh45/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh45/deps" deps
sed -e "s|/vh45\"|/$(basename "$stage")\"|" -e '/^ *touch /d' -e 's|jobs="$R/pending294.json"|jobs="$stage/jobs.json"|' ../vh45/worker.sh >worker.sh
python - <<'PY'
import json
jobs=[j for j in json.load(open('../pending294.json')) if j['key'] in ('341_1','415_1','181_2','171_2')]
print([j['key'] for j in jobs])
assert len(jobs)==4
json.dump(jobs,open("jobs.json","w"))
PY
export VH_SELECTION=1
seq 0 3|xargs -P 4 -I% bash worker.sh % --v19
