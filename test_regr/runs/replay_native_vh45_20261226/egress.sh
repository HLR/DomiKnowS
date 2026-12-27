set -eu
source activate.sh
stage=$(mktemp -d "$R/egress45_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../debug45_ozj4CW/. .
python - <<'PY'
from pathlib import Path
p=Path('domiknows/embodiedAgent/unity/loading.py')
s=p.read_text()
needle='                    if receiver == "dishwasher":\n                        # Enter'
assert s.count(needle)==1
p.write_text(s.replace(needle,'''                    if receiver=="sink":
                        for axis,delta in [(2,-.44),(0,.44),(2,.72),(0,-.8)]:
                            retreat=np.array(init)
                            retreat[axis]+=delta
                            high=above.copy()
                            high[1]=max(high[1]+.45,init[1]+.35)
                            lift=retreat.copy()
                            lift[1]=high[1]
                            yield support,a,b,(low,high[:3] if False else upper_save),[init,retreat,lift,high,above,target],"retreat"
'''.replace('high','plateau').replace('plateau[:3] if False else upper_save','high')+needle))
PY
python -u check.py >hits
head -8 hits
tail -1 trial-results.jsonl
wc -l hits



