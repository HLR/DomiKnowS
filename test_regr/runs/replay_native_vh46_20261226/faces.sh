set -eu
source activate.sh
stage=$(mktemp -d "$R/faces46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../mesh46_ZbLNGM/{*.cs,*.py,observation,build.sh,isolates.json} .
ln -s "$R/vh45/deps" deps
sed "s|/mesh46_ZbLNGM\"|/$(basename "$stage")\"|" ../mesh46_ZbLNGM/worker.sh >worker.sh
python - <<'PY'
from pathlib import Path
p=Path("LiveActions.cs")
s=p.read_text()
needle='            foreach(float x in new[]{0f,.2f,-.2f,.45f,-.45f,.75f,-.75f})'
assert needle in s
s=s.replace(needle,'''            if(HeldQuery.plate){
                var c=HeldQuery.plate;
                var mesh=c.sharedMesh;
                if(!mesh.isReadable){Audit("unreadable mesh");return false;}
                var vertices=mesh.vertices;
                var tri=mesh.triangles;
                int count=0;
                for(int j=0;j<tri.Length;j+=3){
                    var a=c.transform.TransformPoint(vertices[tri[j]]);
                    var l=c.transform.TransformPoint(vertices[tri[j+1]]);
                    var r=c.transform.TransformPoint(vertices[tri[j+2]]);
                    var normal=Vector3.Cross(l-a,r-a).normalized;
                    if(normal.y<.3f)continue;
                    count++;
                    var center=(a+l+r)/3f;
                    var offset=center-b.center-Vector3.up*b.extents.y;
                    if(!TestPort(b,offset))continue;
                    Audit("selected-face "+j+" "+Vec27(center)+" "+Vec27(normal));
                    relativePort=offset;
                    return true;
                }
                Audit("tested-faces "+count);
                return false;
            }
'''+needle,1)
p.write_text(s)
PY
bash build.sh >build.log
export VH_METER=1
bash worker.sh 0 --v19 --isolated
grep -E 'selected-face|tested-faces|unreadable mesh|live-end|parcel-hit' batch/virtualhome/isolated30/*.audit|tail -16
