set -eu
source activate.sh
stage=$(mktemp -d "$R/grips47_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh46cal/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh46cal/deps" deps
sed -e "s|/vh46cal\"|/$(basename "$stage")\"|" -e '/^ *touch /d' ../vh46cal/worker.sh >worker.sh
python - <<'PY'
import json
scripts=json.load(open('../vh46cal/scripts13.json'))
pairs=[('415_1',4,0),('171_2',9,0),('171_2',13,0),('181_2',10,1),('341_1',4,0),('875_1',7,0)]
json.dump([dict(key=k,label=f'{k}-op{i}',source='vh',cmd=scripts[k][i],limit=i+add) for k,i,add in pairs],open('isolates.json','w'))
PY
export VH_SELECTION=1 VH_INTERACTIONS=1 VH_DETAIL=1
seq 0 5|xargs -P 4 -I% bash worker.sh % --v19 --isolated
