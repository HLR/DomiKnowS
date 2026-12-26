#!/usr/bin/env bash
# Run after an initial physical pass using its remaining.csv.
set -euo pipefail
stage=$(basename "$PWD")
[[ "$stage" =~ ^vh[0-9]+[a-z]*$ ]] || exit 2
python - "$1" <<'PY'
import csv,json,sys
scripts=json.load(open("scripts13.json"))
pending=set()
for row in csv.DictReader(open(sys.argv[1],encoding="utf-8-sig")):
    p,i=row["plan"],int(row["index"])
    if row["command"] != scripts[p][i]:raise ValueError("Reference mismatch")
    if row["finding"]=="obstructed grasp" and "<sink>" in row["command"]:
        pending.add((p,i))
jobs=[j for j in json.load(open("basin.json")) if (j["key"],j["limit"]) in pending]
json.dump(jobs,open("blocked-basins.json","w"))
PY
if [[ $(cat blocked-basins.json) == "[]" ]];then exit 0;fi
for i in {1..9};do
    mode=basin$i
    dest="$R/$stage$mode"
    mkdir "$dest"
    cp -a "$R/${stage}basin"/{*.cs,*.py,observation} "$dest/"
    cp blocked-basins.json "$dest/isolates.json"
    sed "s|/$stage\"|/$stage$mode\"|" worker.sh >"$dest/worker.sh"
    ln -s "$dest/batch/virtualhome/isolated30" "batch/virtualhome/$mode"
    export VH_SELECTION=0 VH_WRIST=2 VH_PREDECESSORS=0
    seq 0 5 | xargs -P6 -I% bash "$dest/worker.sh" % --v19 --isolated >"$mode.log" 2>&1
done
