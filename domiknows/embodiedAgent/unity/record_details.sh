#!/usr/bin/env bash
# Supplemental controller and mesh recordings for the calibrated reconstruction.
set -euo pipefail
cd "$R/vh45"
python - <<'PY'
import json
scripts=json.load(open("scripts13.json"))
batches={"detail":[],"meter":[],"textiles":[]}
for key,actions in scripts.items():
    opened=False
    for i,cmd in enumerate(actions):
        job=dict(key=key,label=f"{key}-op{i}",cmd=cmd,limit=i+1,source="vh")
        if cmd.startswith("[PUTBACK] <dish_soap>") and "<plate>" in cmd:
            batches["meter"].append(job)
        if "<washing_machine>" in cmd and cmd.startswith(("[OPEN]","[CLOSE]","[PUTBACK]")):
            batches["textiles"].append(job)
        if opened or not cmd.startswith("[OPEN]"):
            continue
        if not any(f"<{x}>" in cmd for x in ("toilet","nightstand","desk","coffe_maker",
                       "freezer","washing_machine","dishwasher","mail")):
            continue
        if "<freezer>" in cmd and not any(l.startswith("[POUR]") for l in actions):
            continue
        batches["detail"].append(job)
        opened=True
for name,batch in batches.items():
    with open(name+".json","w") as stream:
        json.dump(batch,stream)
PY
modes=(detail textiles meter)
if (( $# )); then modes=("$@"); fi
for mode in "${modes[@]}";do
    export VH_PREDECESSORS=0 VH_METER=0 VH_DETAIL=0 VH_SELECTION=0 VH_WRIST=0
    case "$mode" in
        detail) export VH_DETAIL=1 VH_PREDECESSORS=1 ;;
        textiles) export VH_DETAIL=1 ;;
        meter) export VH_METER=1 VH_SELECTION=1 VH_DETAIL=1 ;;
        *) exit 2 ;;
    esac
    dest="$R/vh45$mode"
    mkdir -p "$dest"
    cp -a *.cs *.py observation "$dest/"
    cp "$mode.json" "$dest/isolates.json"
    sed "s|/vh45\\\"|/vh45$mode\\\"|" worker.sh >"$dest/worker.sh"
    ln -sfn "$dest/batch/virtualhome/isolated30" "batch/virtualhome/$mode"
    seq 0 5 | xargs -P6 -I% bash "$dest/worker.sh" % --v19 --isolated >"$dest/$mode.log" 2>&1
    touch "$dest/$mode.done"
done
