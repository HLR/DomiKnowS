#!/usr/bin/env bash
# Supplemental prefixes, with independent recordings for alternative controllers.
set -euo pipefail
cd "$R/vh45"
python - "${1:-../vh44/remaining.csv}" <<'PY'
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
# Schedule first grasps and later blocked loads even when an earlier
# replay already recovered them. Never use a previous pass as evidence.
python - <<'PY'
import json
scripts=json.load(open("scripts13.json"))
jobs=json.load(open("wrist.json"))
seen={j["label"] for j in jobs}
for key,commands in scripts.items():
    first=True
    for i,cmd in enumerate(commands):
        if not (cmd.startswith("[PUTBACK]") and "<dishwasher>" in cmd):
            continue
        if "<dish_soap>" in cmd:
            continue
        label=f"{key}-op{i}"
        if first and label not in seen:
            jobs.append(dict(key=key,label=label,source="vh",cmd=cmd,limit=i+1))
        first=False
json.dump(jobs,open("wrist.json","w"))
for key,commands in scripts.items():
    for i,cmd in enumerate(commands):
        if cmd.startswith("[PUTIN]") and "<freezer>" in cmd and i and commands[i-1].startswith("[GRAB]"):
            jobs.append(dict(key=key,label=f"{key}-op{i}",source="vh",cmd=cmd,limit=i+1))
json.dump(jobs,open("reach.json","w"))
basin=[j for j in json.load(open("checkpoint.json")) if "<sink>" in scripts[j["key"]][j["limit"]]]
json.dump(basin,open("basin.json","w"))
json.dump(json.load(open("predecessor.json")),open("sequence.json","w"))
PY
modes=(basin wrist reach predecessor pregrip sequence)
if (( $# > 1 ));then modes=("${@:2}");fi
for mode in "${modes[@]}"; do
    stage="$R/vh45$mode"
    mkdir -p "$stage"
    cp -a *.cs *.py observation "$stage/"
    cp "$mode.json" "$stage/isolates.json"
    sed "s|/vh45\\\"|/vh45$mode\\\"|" worker.sh >"$stage/worker.sh"
    ln -sfn "$stage/batch/virtualhome/isolated30" "batch/virtualhome/$mode"
    export VH_SELECTION=0
    if [[ "$mode" == sequence ]];then
        export VH_SELECTION=1 VH_PREDECESSORS=1 VH_WRIST=0
    elif [[ "$mode" == wrist ]];then
        export VH_WRIST=1 VH_PREDECESSORS=0
    elif [[ "$mode" == reach || "$mode" == basin ]];then
        export VH_WRIST=2 VH_PREDECESSORS=0
    else
        export VH_WRIST=0 VH_PREDECESSORS=1
    fi
    seq 0 5 | xargs -P6 -I% bash "$stage/worker.sh" % --v19 --isolated >"$mode.log" 2>&1
    touch "$mode.done"
done
