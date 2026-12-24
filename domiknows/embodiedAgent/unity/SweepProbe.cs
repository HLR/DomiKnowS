// Evidence collection only. Sampled triangle contacts cannot certify intervals.
using System;
using System.Collections.Generic;
using UnityEngine;
using StoryGenerator.Utilities;

public sealed partial class Observer {
    static readonly bool ProbeEnabled=Environment.GetEnvironmentVariable("VH_SWEEP_PROBE")=="1";
    readonly Dictionary<BoxCollider,Matrix4x4> initialBoxes=new Dictionary<BoxCollider,Matrix4x4>();
    void StartProbe(int line) {
        initialBoxes.Clear();
        if(!ProbeEnabled)return;
        var script=Plan();
        if(line<0 || line>=script.Length)return;
        var fields=script[line].Split('\t');
        int id;
        if(fields.Length<2 || !int.TryParse(fields[1],out id))return;
        var root=Instance(id);
        if(!root)return;
        foreach(var c in root.GetComponentsInChildren<Collider>()){
            var owner=Identify(c.transform);
            if(owner==null || owner.id!=id || !c.enabled || c.isTrigger)continue;
            var rb=c.attachedRigidbody;
            var mat=c.sharedMaterial;
            Audit("physical-part\t"+line+"\t"+id+"\t"+c.GetInstanceID()+"\t"+
                (mat?Clean(mat.name):"-")+"\t"+(rb?rb.mass.ToString("R"):"-")+"\t"+
                (rb?V(rb.centerOfMass):"-")+"\t"+(rb?V(rb.inertiaTensor):"-"));
            var box=c as BoxCollider;
            if(box && (fields[0]=="OPEN" || fields[0]=="CLOSE"))
                initialBoxes[box]=box.transform.localToWorldMatrix;
        }
    }
    static bool Outside(Vector3 axis,Vector3 a,Vector3 b,Vector3 c,Vector3 h){
        float r=Mathf.Abs(axis.x)*h.x+Mathf.Abs(axis.y)*h.y+Mathf.Abs(axis.z)*h.z;
        float x=Vector3.Dot(axis,a),y=Vector3.Dot(axis,b),z=Vector3.Dot(axis,c);
        return (x>r && y>r && z>r)||(x< -r && y< -r && z< -r);
    }
    static bool EdgeOutside(Vector3 e,Vector3 a,Vector3 b,Vector3 c,Vector3 h){
        return Outside(Vector3.Cross(e,Vector3.right),a,b,c,h) ||
               Outside(Vector3.Cross(e,Vector3.up),a,b,c,h) ||
               Outside(Vector3.Cross(e,Vector3.forward),a,b,c,h);
    }
    static bool Intersects(Vector3 a,Vector3 b,Vector3 c,Vector3 h){
        if(Outside(Vector3.right,a,b,c,h)||Outside(Vector3.up,a,b,c,h)||Outside(Vector3.forward,a,b,c,h))return false;
        return !Outside(Vector3.Cross(b-a,c-a),a,b,c,h) && !EdgeOutside(b-a,a,b,c,h)
            && !EdgeOutside(c-b,a,b,c,h) && !EdgeOutside(a-c,a,b,c,h);
    }
    void SkinProbe(Vector3[] vertices,int[] triangles,SkinnedMeshRenderer skin){
        if(!ProbeEnabled || initialBoxes.Count==0)return;
        foreach(var item in initialBoxes){
            var box=item.Key;
            if(!box || !box.enabled || !box.gameObject.activeInHierarchy ||
               box.transform.localToWorldMatrix.Equals(item.Value))continue;
            var world=box.bounds;
            int count=0;
            if(world.Intersects(skin.bounds)){
                var inv=box.transform.worldToLocalMatrix;
                var h=box.size*.5f;
                h=new Vector3(Mathf.Abs(h.x),Mathf.Abs(h.y),Mathf.Abs(h.z));
                for(int i=0;i<triangles.Length;i+=3){
                    var a=inv.MultiplyPoint3x4(vertices[triangles[i]])-box.center;
                    var b=inv.MultiplyPoint3x4(vertices[triangles[i+1]])-box.center;
                    var c=inv.MultiplyPoint3x4(vertices[triangles[i+2]])-box.center;
                    if(Intersects(a,b,c,h))count++;
                }
            }
            Audit("skin-box\t"+currentLine+"\t"+tick+"\t"+Time.frameCount+"\t"+box.GetInstanceID()+
                  "\t"+skin.GetInstanceID()+"\t"+count+"\t"+V(world.min)+"\t"+V(world.max));
        }
    }
}
