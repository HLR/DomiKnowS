set -eu
source activate.sh
stage=$(mktemp -d "$R/meter46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../vh45/{*.cs,*.py,observation,build.sh} .
ln -s "$R/vh45/deps" deps
cp ../vh45/meter.json isolates.json
sed -e "s|/vh45\"|/$(basename "$stage")\"|" -e '/^ *touch /d' ../vh45/worker.sh >worker.sh
python - <<'PY'
from pathlib import Path
p=Path("validate.py")
s=p.read_text()
needle="                        spec=plate_meter(script,self.original)"
assert needle in s
s=s.replace(needle,'''                        if script[-2].startswith("[FIND] <plate>"):
                            script.insert(len(script)-2,script[-2].replace("[FIND]", "[WALK]"))
                            self.indices[-2]+=1
                            self.indices[-1]+=1
'''+needle)
p.write_text(s)
p=Path("LiveActions.cs")
s=p.read_text().replace("Vector3 delta=tip-a.center;",'''Vector3 delta=tip-a.center;
            if(phase=="aim" && offset==Vector3.zero) Audit("port-probe "+a.center+" "+tip+" "+delta.magnitude+" "+target.name+" "+SelectionRecovery);''').replace("if(first.collider.transform!=target && !first.collider.transform.IsChildOf(target))return false;",'''if(first.collider.transform!=target && !first.collider.transform.IsChildOf(target)){Audit("parcel-block "+first.collider.name);return false;}''')
p.write_text(s)
PY
bash build.sh >build.log
export VH_METER=1
printf '%s\n' 0 1|xargs -P 2 -I% bash worker.sh % --v19 --isolated
for f in batch/virtualhome/isolated30/*.audit;do echo "$f";grep -E 'port-probe|parcel-block|live-end|parcel-hit' "$f"|tail -4 || true;done
