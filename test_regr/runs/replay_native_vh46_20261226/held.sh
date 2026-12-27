set -eu
source activate.sh
stage=$(mktemp -d "$R/held46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../ports46_TBTDSe/{*.cs,*.py,observation,build.sh,isolates.json} .
ln -s "$R/vh45/deps" deps
sed "s|/ports46_TBTDSe\"|/$(basename "$stage")\"|" ../ports46_TBTDSe/worker.sh >worker.sh
python - <<'PY'
from pathlib import Path
p=Path("LiveActions.cs")
s=p.read_text()
needle='            if(phase=="aim" && offset==Vector3.zero) Audit'
assert needle in s
s=s.replace(needle,'''            if(phase=="aim" && offset==Vector3.zero){
                Audit("plate-state "+Held(target)+" "+target.up+" "+Vec27(b.center)+" "+Vec27(b.extents));
                foreach(var c in target.GetComponentsInChildren<Collider>()){
                    Audit("plate-collider "+c.name+" "+c.GetType()+" "+c.enabled+" "+c.isTrigger+" "+c.gameObject.layer+" "+Vec27(c.bounds.center)+" "+Vec27(c.bounds.extents));
                }
            }
'''+needle)
p.write_text(s)
PY
bash build.sh >build.log
export VH_METER=1
bash worker.sh 0 --v19 --isolated
grep -E 'plate-|live-end|parcel-hit' batch/virtualhome/isolated30/*.audit|head -10
