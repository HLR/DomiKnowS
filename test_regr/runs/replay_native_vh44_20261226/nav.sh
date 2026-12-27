set -eu
source activate.sh
stage=$(mktemp -d "$R/navigation44_XXXXXX")
echo "$stage"
cd "$R/vh44"
cp -a *.cs *.py observation "$stage/"
sed -e "s|/vh44\"|/$(basename "$stage")\"|" -e '/^ *touch /d' worker.sh >"$stage/worker.sh"
python - "$stage" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
jobs=[j for f in ('checkpoint','grip','isolates') for j in json.load(open(f+'.json')) if (f,j['key']) in [('checkpoint','26_1'),('checkpoint','429_2'),('grip','488_2'),('grip','750_2'),('isolates','617_2')]]
assert len(jobs)==5
json.dump(jobs,open(out/'isolates.json','w'))
p=out/'fixture_reset.py'
s=p.read_text()
needle='        mapping.append(len(commands))\n        commands.append(line)\n    return commands, drives, mapping'
assert needle in s
s=s.replace(needle,'''        if verb=='WALK' and ids:
            if obj.get('class_name')=='sink':
                for a in reset['edges']:
                    if a['from_id']==int(ids[0]) and a['relation_type']=='INSIDE' and nodes[a['to_id']]['class_name'] in ('kitchencounter','bathroomcounter'):
                        commands.append("[WALK] <{}> ({})".format(nodes[a['to_id']]['class_name'],a['to_id']))
            if obj.get('class_name')=='cup' and (int(ids[0]),319) in locations and current_room==201:
                commands.extend(["[WALK] <phone> (247)","[WALK] <home_office> (319)"])
                current_room=319
            if obj.get('class_name')=='faucet' and current_room==319:
                commands.append("[WALK] <dining_room> (201)")
            if obj.get('class_name')=='nightstand':
                commands.append("[WALK] <bed> (105)")
'''+needle)
p.write_text(s)
PY
seq 0 4 | xargs -P 3 -I% bash "$stage/worker.sh" % --v18 --isolated
