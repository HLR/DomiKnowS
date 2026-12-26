set -eu
source activate.sh
stage=$(mktemp -d "$R/direct47_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh46cal/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh46cal/deps" deps
sed -e "s|/vh46cal\"|/$(basename "$stage")\"|" -e '/^ *touch /d' ../vh46cal/worker.sh >worker.sh
python - <<'PY'
import json
from pathlib import Path
p=Path('selection_routes.py')
s=p.read_text()
a=s.index('        if verb == "FIND" and obj in held')
b=s.index('        if verb == "PUTBACK"',a)
p.write_text(s[:a]+s[b:])
scripts=json.load(open('../vh46cal/scripts13.json'))
pairs=[('415_1',4,0),('650_2',6,0),('783_1',6,0),('815_2',6,0),('190_1',6,0),('487_1',6,0)]
json.dump([dict(key=k,label=f'{k}-op{i}',source='vh',cmd=scripts[k][i],limit=i+add) for k,i,add in pairs],open('isolates.json','w'))
PY
export VH_SELECTION=1 VH_INTERACTIONS=1 VH_DETAIL=1
seq 0 5|xargs -P 4 -I% bash worker.sh % --v19 --isolated

