set -eu
source activate.sh
stage=$(mktemp -d "$R/turn44_XXXXXX")
echo "$stage"
cd "$R/vh44"
for mode in reach;do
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
    cp build.sh "$out/"
    ln -s "$R/vh44/deps" "$out/deps"
    (cd "$out"
    python - <<'PY'
from pathlib import Path
p=Path("LiveCheckpoint.cs")
s=p.read_text()
needle='        if(!item || !nav || !nav.isOnNavMesh || nav.pathPending || nav.velocity.sqrMagnitude>.001f)yield break;'
assert s.count(needle)==1
s=s.replace(needle,'''        if(item && nav && nav.isOnNavMesh){
            for(int t=0;t<90 && (nav.pathPending || nav.velocity.sqrMagnitude>.001f);t++) yield return new WaitForFixedUpdate();
            Audit("reach-start\\t"+line+"\\t"+id+"\\t"+Vec27(item.position)+"\\t"+Vec27(nav.transform.position)+"\\t"+nav.velocity.sqrMagnitude);
        }
'''+needle)
s=s.replace('0f,-20f,20f,-30f,30f,-40f,40f','-40f,40f,-55f,55f,-30f,30f,-20f,20f,0f')
p.write_text(s)
PY
    bash build.sh >build.log)

    export VH_PREDECESSORS=0 VH_WRIST=1
    if [ "$mode" = reach ];then export VH_WRIST=2;fi
    seq 0 4 | xargs -P 3 -I% bash "$out/worker.sh" % --v18 --isolated
done

