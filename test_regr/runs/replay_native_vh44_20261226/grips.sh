set -eu
source activate.sh
stage=$(mktemp -d "$R/grips44_XXXXXX")
echo "$stage"
cd "$R/vh44"
for mode in reach wrist;do
    out="$stage/$mode"
    mkdir "$out"
    cp -a *.cs *.py observation "$out/"
    python - "$out/isolates.json" <<'PY'
import json,sys
scripts=json.load(open("scripts13.json"))
pairs=[("341_1",4),("772_1",17),("190_1",6),("487_1",6),("826_1",9)]
json.dump([dict(key=k,label=k+"-op"+str(i),source="vh",cmd=scripts[k][i],limit=i+1) for k,i in pairs],open(sys.argv[1],"w"))
PY
    sed -e "s|/vh44\"|/$(basename "$stage")/$mode\"|" -e '/^ *touch /d' worker.sh >"$out/worker.sh"
    export VH_PREDECESSORS=0 VH_WRIST=1
    if [ "$mode" = reach ];then export VH_WRIST=2;fi
    seq 0 4 | xargs -P 3 -I% bash "$out/worker.sh" % --v18 --isolated
done
