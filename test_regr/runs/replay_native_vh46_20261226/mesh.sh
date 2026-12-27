set -eu
source activate.sh
stage=$(mktemp -d "$R/mesh46_XXXXXX")
echo "$stage"
cd "$stage"
cp -a ../held46_aucEBy/{*.cs,*.py,observation,build.sh,isolates.json} .
ln -s "$R/vh45/deps" deps
sed "s|/held46_aucEBy\"|/$(basename "$stage")\"|" ../held46_aucEBy/worker.sh >worker.sh
python - <<'PY'
from pathlib import Path
p=Path("LiveActions.cs")
s=p.read_text()
needle='        public HeldQuery(int[] ids){'
assert needle in s
s=s.replace(needle,'''        public static MeshCollider plate;
'''+needle)
needle='            if(changed.Count+bodies.Count>0)Physics.SyncTransforms();'
assert needle in s
s=s.replace(needle,needle+'''
            Transform receiver=Instance(ids[ids.Length-1]);
            if(receiver && receiver.name=="Dish_plate_1" && LiveTool.Held(receiver)){
                MeshCollider original=receiver.GetComponentInChildren<MeshCollider>();
                if(original && original.enabled && !original.isTrigger && original.bounds.size.sqrMagnitude==0f){
                    Audit("missing-bounds "+original.convex+" "+original.gameObject.activeInHierarchy+" "+original.transform.lossyScale+" "+(original.sharedMesh ? original.sharedMesh.vertexCount.ToString() : "null"));
                    if(original.sharedMesh && original.gameObject.activeInHierarchy){
                        var go=new GameObject("HeldPlateQuery");
                        var t=original.transform;
                        go.transform.position=t.position;go.transform.rotation=t.rotation;go.transform.localScale=t.lossyScale;
                        plate=go.AddComponent<MeshCollider>();
                        plate.sharedMesh=original.sharedMesh;
                        plate.convex=original.convex;
                        Physics.SyncTransforms();
                        Audit("query-size "+Vec27(plate.bounds.extents));
                    }
                }
            }
''',1)
s=s.replace('public void Dispose(){','public void Dispose(){ if(plate){plate.enabled=false;UnityEngine.Object.Destroy(plate.gameObject);plate=null;}',1)
s=s.replace('bounds=new Bounds();','if(HeldQuery.plate && obj.name=="Dish_plate_1"){bounds=HeldQuery.plate.bounds;return bounds.size.sqrMagnitude>0;} bounds=new Bounds();',1)
s=s.replace('if(first.collider.transform!=target && !first.collider.transform.IsChildOf(target))','if(first.collider!=HeldQuery.plate && first.collider.transform!=target && !first.collider.transform.IsChildOf(target))')
p.write_text(s)
PY
bash build.sh >build.log
export VH_METER=1
bash worker.sh 0 --v19 --isolated
grep -E 'query-size|missing-bounds|live-end|angle-block|parcel-hit' batch/virtualhome/isolated30/*.audit|tail -12
