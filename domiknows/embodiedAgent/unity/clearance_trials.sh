#!/usr/bin/env bash
# Supplemental measurements only. Never change the primary observation directory.
set -euo pipefail
stage=$(basename "$PWD")
[[ "$stage" =~ ^vh[0-9]+[a-z]*$ ]] || exit 2
python - "$1" <<'PY'
import csv,json,sys
scripts=json.load(open("scripts13.json"))
jobs=[]
for row in csv.DictReader(open(sys.argv[1],encoding="utf-8-sig")):
    p,i=row["plan"],int(row["index"])
    cmd=scripts[p][i]
    if cmd!=row["command"]:raise ValueError("Reference mismatch")
    if row["finding"] in ("obstructed grasp","reserved grasp access") and cmd.startswith(("[PUTBACK]","[PUTIN]")):
        jobs.append(dict(key=p,label=f"{p}-op{i}",cmd=cmd,limit=i+1,source="vh"))
assert jobs
json.dump(jobs,open("clearance.json","w"))
PY
for mode in leftstep rightstep inward outward clockwise counterturn wideturn shortstep selected;do
    dest="$R/$stage$mode"
    mkdir -p "$dest"
    cp -a *.cs *.py observation "$dest/"
    python - "$mode" "$1" "$dest/isolates.json" <<'PY'
import csv,json,sys
mode,previous,out=sys.argv[1:]
scripts=json.load(open("scripts13.json"))
jobs=json.load(open("clearance.json"))
if mode=="wideturn":
    jobs=[j for j in jobs if j["cmd"].startswith("[PUTBACK] <plate>")]
elif mode=="shortstep":
    # Diagnostic only. A changed OPEN stance requires its own sweep certificate.
    jobs=[j for j in jobs if "<dishwasher>" in j["cmd"] and j["limit"]>=2
          and scripts[j["key"]][j["limit"]-2].startswith("[OPEN]")]
elif mode=="selected":
    jobs=[]
    for row in csv.DictReader(open(previous,encoding="utf-8-sig")):
        if row["finding"]!="Missing grasp trace":continue
        key,index=row["plan"],int(row["index"])
        jobs.append(dict(key=key,label=f"{key}-op{index}",limit=index,cmd=row["command"],source="vh"))
json.dump(jobs,open(out,"w"))
PY
    if [[ $(cat "$dest/isolates.json") == "[]" ]];then continue;fi
    sed "s|/$stage\\\"|/$stage$mode\\\"|" worker.sh >"$dest/worker.sh"
    ln -sfn "$dest/batch/virtualhome/isolated30" "batch/virtualhome/$mode"
    export VH_SELECTION=0 VH_DETAIL=0 VH_METER=0 VH_INTERACTIONS=0 VH_PREDECESSORS=0 VH_WRIST=3
    if [[ "$mode" == rightstep ]]; then export VH_WRIST=4;fi
    if [[ "$mode" == inward ]]; then export VH_WRIST=5;fi
    if [[ "$mode" == outward ]]; then export VH_WRIST=6;fi
    if [[ "$mode" == clockwise ]]; then export VH_WRIST=7;fi
    if [[ "$mode" == counterturn ]]; then export VH_WRIST=8;fi
    if [[ "$mode" == wideturn ]]; then export VH_WRIST=9;fi
    if [[ "$mode" == shortstep ]]; then export VH_WRIST=10;fi
    if [[ "$mode" == selected ]]; then export VH_WRIST=0 VH_SELECTION=1 VH_DETAIL=1;fi
    seq 0 5 | xargs -P6 -I% bash "$dest/worker.sh" % --v19 --isolated >"$mode.log" 2>&1
    touch "$mode.done"
done
