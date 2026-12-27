set -eu
source activate.sh
stage=$(mktemp -d "$R/stance45_XXXXXX")
echo "$stage"
cd "$R/vh45"
for mode in left center right; do
    out="$stage/$mode"
    mkdir "$out"
    cp -a *.cs *.py observation build.sh "$out/"
    ln -s "$R/vh45/deps" "$out/deps"
    sed -e "s|/vh45\"|/$(basename "$stage")/$mode\"|" -e '/^ *touch /d' worker.sh >"$out/worker.sh"
    python - "$out" "$mode" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
jobs=[j for j in json.load(open('checkpoint.json')) if j['key']=='26_1']
assert len(jobs)==1
json.dump(jobs,open(out/'isolates.json','w'))
p=out/'fixture_reset.py'
s=p.read_text()
needle='        mapping.append(len(commands))\n        commands.append(line)\n    return commands, drives, mapping'
assert needle in s
s=s.replace(needle,'''        if verb=='WALK' and ids:
            if obj.get('class_name')=='cup' and (int(ids[0]),319) in locations and current_room==201:
                assert nodes[247]['class_name']=='phone' and (247,201) in locations
                commands.extend(["[WALK] <phone> (247)","[WALK] <home_office> (319)"])
                current_room=319
            if obj.get('class_name')=='faucet' and current_room==319:
                commands.append("[WALK] <dining_room> (201)")
'''+needle)
p.write_text(s)
if sys.argv[2]!='stock':
    p=out/'Recovery.cs'
    s=p.read_text()
    degree={'center':180,'left':202,'right':158}[sys.argv[2]]
    needle='var pos=originProbe+Quaternion.Euler(0,z*11.25f,0)*Vector3.forward*reachProbe;'
    assert needle in s
    s=s.replace(needle,'var pos=originProbe+Quaternion.Euler(0,'+str(degree)+'f+z*11.25f,0)*Vector3.forward*reachProbe;').replace('new[]{.62f,.80f,.99f,1.15f}','new[]{.99f,1.15f,.80f,.62f}')
    s=s.replace('if(original.Count!=0) return original;', 'if(target.name=="Sink")original.Clear(); if(original.Count!=0) return original;').replace("original.Count>=6","original.Count>=1").replace(".99f,1.15f,.80f,.62f","1.15f,.99f,.80f,.62f")
    p.write_text(s)
PY
    if [[ "$mode" != stock ]]; then (cd "$out";bash build.sh >build.log);fi
done
export VH_WRIST=0 VH_PREDECESSORS=0
printf '%s\n' left center right | xargs -P 4 -I% bash "$stage/%/worker.sh" 0 --v19 --isolated
