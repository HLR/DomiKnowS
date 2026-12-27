set -eu
source activate.sh
stage=$(mktemp -d "$R/approach44_XXXXXX")
echo "$stage"
cd "$R/vh44"
for mode in 226 247 292 295 297;do
    out="$stage/$mode"
    mkdir "$out"
    cp -a *.cs *.py observation "$out/"
    sed -e "s|/vh44\"|/$(basename "$stage")/$mode\"|" -e '/^ *touch /d' worker.sh >"$out/worker.sh"
    cp "$R/navigation44_xOodwB/fixture_reset.py" "$out/"
    python - "$out" "$mode" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
j=[j for j in json.load(open("checkpoint.json")) if j["key"]=="26_1"]
assert len(j)==1
json.dump(j,open(out/'isolates.json','w'))
p=out/'fixture_reset.py'
s=p.read_text()
needle='        mapping.append(len(commands))\n        commands.append(line)\n    return commands, drives, mapping'
assert needle in s
s=s.replace(needle,'''        if verb=='FIND' and obj.get("class_name")=='sink':
            waypoint='''+sys.argv[2]+'''
            commands.append("[WALK] <{}> ({})".format(nodes[waypoint]['class_name'],waypoint))
'''+needle)
p.write_text(s)
PY
done
printf '%s\n' 226 247 292 295 297 | xargs -P 3 -I% bash "$stage/%/worker.sh" 0 --v18 --isolated
