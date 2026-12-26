using System;
using StoryGenerator.CharInteraction;
using System.Collections.Generic;
using System.Text;
using UnityEngine;

// Calibrated reconstruction only. Never change scale or drop existing contents.
public sealed partial class Observer {
    static bool Detailed { get {return Environment.GetEnvironmentVariable("VH_DETAIL")=="1";} }

    static void InspectAssembly(GameObject target) {
        if(!Detailed || !target)return;
        var owner=Identify(target.transform);
        if(owner==null)return;
        var key=owner.id+"\t"+Clean(owner.class_name)+"\t";
        foreach(var hand in target.GetComponentsInChildren<HandInteraction>(true))
            Audit("asset-switch\t"+key+Clean(hand.name)+"\t"+hand.isActiveAndEnabled+"\t"+OpenSwitch(hand));
        foreach(var f in target.GetComponentsInChildren<MeshFilter>(true)){
            if(!f.sharedMesh)continue;
            var mesh=f.sharedMesh;
            var renderer=f.GetComponent<Renderer>();
            var labels=new List<string>();
            if(renderer)foreach(var m in renderer.sharedMaterials)if(m)labels.Add(Clean(m.name));
            Audit("asset-mesh\t"+key+Clean(f.name)+"\t"+Clean(mesh.name)+"\t"+
                  mesh.vertexCount+"\t"+mesh.isReadable+"\t"+String.Join(",",labels.ToArray()));
        }
    }

    static void Surface(Collider c,int id) {
        if(!Detailed || !c || !c.enabled || c.isTrigger)return;
        var owner=Identify(c.transform);
        if(owner==null || owner.class_name!="toilet" || !owner.transform)return;
        // Express the rigid render mesh in the corresponding collider's frame.
        var box=c as BoxCollider;
        if(!box)return;
        foreach(var f in owner.transform.GetComponentsInChildren<MeshFilter>()){
            if(!f.sharedMesh)continue;
            var parent=f.transform;
            while(parent && parent!=owner.transform && parent!=c.transform)parent=parent.parent;
            if(parent!=c.transform && !(parent==owner.transform && c.name=="Collider" &&
                f.transform==owner.transform))continue;
            var mesh=f.sharedMesh;
            if(!mesh.isReadable){Audit("surface-unreadable\t"+id+"\t"+Clean(mesh.name));continue;}
            var b=new StringBuilder("surface\t"+id+"\t"+Clean(mesh.name)+"\t");
            foreach(var v in mesh.vertices)
                b.Append(V(c.transform.InverseTransformPoint(f.transform.TransformPoint(v))-box.center)).Append(';');
            b.Append('\t');
            foreach(var j in mesh.triangles)b.Append(j).Append(',');
            Audit(b.ToString());
        }
    }

    static void ArrangeGarments(string[] specs) {
        if(!Detailed)return;
        var groups=new Dictionary<int,List<int>>();
        foreach(var s in specs){
            if(!s.StartsWith("textile "))continue;
            var a=s.Split(' ');
            int dest=int.Parse(a[1]), child=int.Parse(a[2]);
            if(!groups.ContainsKey(dest))groups[dest]=new List<int>();
            groups[dest].Add(child);
        }
        foreach(var group in groups){
            var root=Instance(group.Key);
            BoxCollider tray=null;
            foreach(var box in root.GetComponentsInChildren<BoxCollider>()){
                if(!box.enabled || box.isTrigger || !box.transform.parent ||
                   !box.transform.parent.name.Contains("Dishwasher_tray_01") ||
                   box.bounds.size.y>.02f || Mathf.Min(box.bounds.size.x,box.bounds.size.z)<.7f)continue;
                if(tray){tray=null;break;}
                tray=box;
            }
            if(!tray)continue;
            var floor=tray.bounds;
            var saved=new Dictionary<Transform,KeyValuePair<Vector3,Quaternion>>();
            var items=new List<BoxCollider>();
            foreach(var id in group.Value){
                var obj=Instance(id);
                var parts=obj.GetComponentsInChildren<Collider>();
                if(parts.Length!=1 || !(parts[0] is BoxCollider) || !parts[0].enabled ||
                   parts[0].isTrigger || saved.ContainsKey(obj))break;
                saved[obj]=new KeyValuePair<Vector3,Quaternion>(obj.position,obj.rotation);
                items.Add((BoxCollider)parts[0]);
            }
            if(items.Count!=group.Value.Count)continue;
            // Largest garment first, with the next pickup on top for equal boxes.
            items.Sort((a,b)=>{
                int size=b.bounds.size.y.CompareTo(a.bounds.size.y);
                if(size!=0)return size;
                return group.Value.IndexOf(Identify(a.transform).id).CompareTo(group.Value.IndexOf(Identify(b.transform).id));
            });
            var support=floor;
            bool ok=true;
            foreach(var box in items){
                var obj=Identify(box.transform).transform;
                if(!saved.ContainsKey(obj)){ok=false;break;}
                // Lay the longest dimension down the tray. Preserve the measured box.
                obj.rotation=Quaternion.Euler(0,90,0)*Quaternion.Euler(0,0,90)*obj.rotation;
                Physics.SyncTransforms();
                var size=box.bounds.size;
                if(size.y>.08f || size.x>support.size.x+.001f || size.z>support.size.z+.001f ||
                   support.max.y+size.y>floor.max.y+.195f){ok=false;break;}
                var center=new Vector3(floor.center.x,support.max.y+size.y*.5f+.0002f,floor.center.z);
                obj.position+=center-box.bounds.center;
                Physics.SyncTransforms();
                support=box.bounds;
                if(Vector3.Distance(center,support.center)>.0005f){ok=false;break;}
            }
            foreach(var box in items){
                if(!ok)break;
                foreach(var other in Physics.OverlapBox(box.bounds.center,
                       box.bounds.extents-Vector3.one*.0001f,Quaternion.identity,~0,QueryTriggerInteraction.Ignore)){
                    if(other!=box){ok=false;break;}
                }
            }
            if(!ok){
                foreach(var q in saved){q.Key.position=q.Value.Key;q.Key.rotation=q.Value.Value;}
                Physics.SyncTransforms();
                Audit("textile-blocked\t"+group.Key);
                continue;
            }
            foreach(var box in items)
                Audit("textile-reset\t"+group.Key+"\t"+Identify(box.transform).id+"\t"+V(box.bounds.center)+"\t"+V(box.bounds.size));
        }
    }
}
