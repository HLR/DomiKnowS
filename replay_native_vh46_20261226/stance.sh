set -eu
source activate.sh
stage=$(mktemp -d "$R/stance46_XXXXXX")
echo "$stage"
cd "$R/vh45"
for mode in stock left center right; do
    out="$stage/$mode"
    mkdir "$out"
    cp -a *.cs *.py observation build.sh "$out/"
    ln -s "$R/vh45/deps" "$out/deps"
    sed -e "s|/vh45\"|/$(basename "$stage")/$mode\"|" -e '/^ *touch /d' -e 's|jobs="$R/pending294.json"|jobs="$stage/jobs.json"|' worker.sh >"$out/worker.sh"
    python - "$out" "$mode" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
jobs=[j for j in json.load(open('../pending294.json')) if j['key']=='341_1']
assert len(jobs)==1
json.dump(jobs,open(out/'jobs.json','w'))
p=out/'Recovery.cs'
s=p.read_text()
if sys.argv[2]!='stock':
    shift={'left':'-.38f','center':'-.22f','right':'-.52f'}[sys.argv[2]]
    needle='                var alternatives=new System.Collections.Generic.List<Vector3>();'
    assert s.count(needle)==1
    s=s.replace(needle,'                if(target.name.Contains("Kitchen_cabinets")) offset=new Vector3('+shift+',0f,-.2f);\n'+needle)
    p.write_text(s)
PY
    if [[ "$mode" != stock ]]; then (cd "$out";bash build.sh >build.log);fi
done
printf '%s\n' stock left center right | xargs -P 4 -I% bash "$stage/%/worker.sh" 0 --v19
