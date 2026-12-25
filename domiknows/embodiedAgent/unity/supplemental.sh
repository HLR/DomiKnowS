#!/usr/bin/env bash
# Supplemental prefixes, with independent recordings for alternative controllers.
set -euo pipefail
cd "$R/vh44"
python - "${1:-../vh43/remaining.csv}" <<'PY'
import csv,json,sys
from pathlib import Path
from live_actions import ACTIONS
scripts=json.loads(Path("scripts13.json").read_text())
jobs={"wrist":[], "predecessor":[]}
for row in csv.DictReader(open(sys.argv[1],encoding="utf-8-sig")):
    k,i=row["plan"],int(row["index"])
    cmd=scripts[k][i]
    if cmd!=row["command"]:raise ValueError("Different reference script")
    if row["finding"]=="obstructed grasp" and "<dishwasher>" in cmd:
        mode="wrist"
    elif cmd.startswith(("[OPEN]","[CLOSE]","[PUTBACK]","[PUTIN]")) and any(
            x.partition("]")[0][1:] in ACTIONS for x in scripts[k][:i]):
        mode="predecessor"
    else:
        continue
    jobs[mode].append(dict(key=k,label=f"{k}-op{i}",source="vh",cmd=cmd,limit=i+1))
for mode,batch in jobs.items():
    Path(mode+".json").write_text(json.dumps(batch))
    print(mode,len(batch))
PY
python - <<'PY'
import json
from live_actions import ACTIONS
scripts=json.load(open("scripts13.json"))
jobs=[j for j in json.load(open("grip.json")) if any(s.partition("]")[0][1:] in ACTIONS for s in scripts[j["key"]][:j["limit"]])]
json.dump(jobs,open("pregrip.json","w"))
PY
cp wrist.json reach.json
modes=(wrist reach predecessor pregrip)
if (( $# > 1 ));then modes=("${@:2}");fi
for mode in "${modes[@]}"; do
    stage="$R/vh44$mode"
    mkdir -p "$stage"
    cp -a *.cs *.py observation "$stage/"
    cp "$mode.json" "$stage/isolates.json"
    sed "s|/vh44\\\"|/vh44$mode\\\"|" worker.sh >"$stage/worker.sh"
    ln -sfn "$stage/batch/virtualhome/isolated30" "batch/virtualhome/$mode"
    if [[ "$mode" == wrist ]];then
        export VH_WRIST=1 VH_PREDECESSORS=0
    elif [[ "$mode" == reach ]];then
        export VH_WRIST=2 VH_PREDECESSORS=0
    else
        export VH_WRIST=0 VH_PREDECESSORS=1
    fi
    seq 0 5 | xargs -P6 -I% bash "$stage/worker.sh" % --v18 --isolated >"$mode.log" 2>&1
    touch "$mode.done"
done
