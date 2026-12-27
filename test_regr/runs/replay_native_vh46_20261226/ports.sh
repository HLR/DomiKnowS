set -eu
source activate.sh
stage=$(mktemp -d "$R/ports46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../meter46_4XmgBV/{*.cs,*.py,observation,build.sh,isolates.json} .
ln -s "$R/vh45/deps" deps
sed "s|/meter46_4XmgBV\"|/$(basename "$stage")\"|" ../meter46_4XmgBV/worker.sh >worker.sh
python - <<'PY'
from pathlib import Path
p=Path("LiveActions.cs")
s=p.read_text().replace('if(!SelectionRecovery || phase!="aim")','if((!SelectionRecovery && target.name!="Dish_plate_1") || phase!="aim")').replace('0f,.45f,-.45f,.75f,-.75f','0f,.2f,-.2f,.45f,-.45f,.75f,-.75f')
s=s.replace('if(first.normal.y<.3f)return false;','if(first.normal.y<.3f){Audit("angle-block "+first.normal);return false;}')
s=s.replace('if(phase=="aim" && offset==Vector3.zero) Audit','if(phase=="aim" && offset==Vector3.zero) Audit')
p.write_text(s)
PY
bash build.sh >build.log
export VH_METER=1
bash worker.sh 0 --v19 --isolated
grep -E 'port-probe|parcel-block|angle-block|live-end|parcel-hit' batch/virtualhome/isolated30/*.audit|tail -6
