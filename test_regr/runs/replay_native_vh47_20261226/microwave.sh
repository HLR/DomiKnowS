set -eu
source activate.sh
stage=$(mktemp -d "$R/microwave47_XXXXXX")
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
a=s.index('    updated = []',s.index("def interaction_routes"))
s=s[:a]+"""    # Put the source back before reacquiring the receiver with the free hand.
    for i in range(len(out)-4):
        if out[i].startswith("[FIND] <water_glass>") and out[i+1].startswith("[GRAB] <water_glass>") and out[i+2].startswith("[PUTOBJBACK] <water>") and out[i+4].startswith("[CLOSE]"):
            out[i+1:i+3]=[out[i+2],out[i],out[i+1],"[WALK] <microwave> (297)"]
            native=[n+2*(n>i+2) for n in native]
            hosts=[n+2*(n>i+2) for n in hosts]
            break
"""+s[a:]
p.write_text(s)
scripts=json.load(open('../vh46cal/scripts13.json'))
pairs=[('181_2',10,1)]
json.dump([dict(key=k,label=f'{k}-op{i}',source='vh',cmd=scripts[k][i],limit=i+add) for k,i,add in pairs],open('isolates.json','w'))
PY
export VH_SELECTION=1 VH_INTERACTIONS=1 VH_DETAIL=1
seq 0 0|xargs -P 4 -I% bash worker.sh % --v19 --isolated



