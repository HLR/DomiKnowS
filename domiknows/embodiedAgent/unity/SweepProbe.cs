// Evidence collection only. Sampled triangle contacts cannot certify intervals.
using System;
using System.Collections.Generic;
using UnityEngine;
using StoryGenerator.Utilities;

public sealed partial class Observer {
    static readonly bool ProbeEnabled=Environment.GetEnvironmentVariable("VH_SWEEP_PROBE")=="1";
    readonly Dictionary<BoxCollider,Matrix4x4> initialBoxes=new Dictionary<BoxCollider,Matrix4x4>();
    void StartProbe(int line) {
        initialBoxes.Clear();lastSkin.Clear();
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
    // In the calibrated model vertices and the box centre interpolate
    // linearly. Enclose each moving triangle in the previous box frame.
    sealed class SkinFrame {
        public int frame;
        public Vector3[] vertices;
        public Vector3 centre, half;
        public Quaternion rotation;
    }
    readonly Dictionary<long,SkinFrame> lastSkin=new Dictionary<long,SkinFrame>();
    void Interval(BoxCollider box,SkinnedMeshRenderer skin,Vector3[] pts,int[] faces,bool moved){
        long key=((long)box.GetInstanceID()<<32)|(uint)skin.GetInstanceID();
        var tr=box.transform;
        var h=Vector3.Scale(box.size*.5f,tr.lossyScale);
        var now=new SkinFrame{vertices=pts,frame=Time.frameCount,
             centre=tr.TransformPoint(box.center),rotation=tr.rotation,
             half=new Vector3(Mathf.Abs(h.x),Mathf.Abs(h.y),Mathf.Abs(h.z))};
        SkinFrame old;
        lastSkin.TryGetValue(key,out old);
        lastSkin[key]=now;
        if(!moved)return;
        int conflicts=-1;
        if(old!=null && old.frame+1==now.frame && old.vertices.Length==pts.Length &&
           Vector3.Distance(old.half,now.half)<.00001f && faces.Length>0){
            float arc=Quaternion.Angle(old.rotation,now.rotation)*Mathf.Deg2Rad*old.half.magnitude;
            var extent=old.half+Vector3.one*(arc+.0011f);
            var inverse=Quaternion.Inverse(old.rotation);
            conflicts=0;
            for(int i=0;i<faces.Length;i+=3){
                var a=inverse*(old.vertices[faces[i]]-old.centre);
                var b=inverse*(old.vertices[faces[i+1]]-old.centre);
                var c=inverse*(old.vertices[faces[i+2]]-old.centre);
                var da=inverse*(pts[faces[i]]-now.centre)-a;
                var db=inverse*(pts[faces[i+1]]-now.centre)-b;
                var dc=inverse*(pts[faces[i+2]]-now.centre)-c;
                var pad=new Vector3(Mathf.Max(Mathf.Abs(da.x),Mathf.Max(Mathf.Abs(db.x),Mathf.Abs(dc.x))),
                  Mathf.Max(Mathf.Abs(da.y),Mathf.Max(Mathf.Abs(db.y),Mathf.Abs(dc.y))),
                  Mathf.Max(Mathf.Abs(da.z),Mathf.Max(Mathf.Abs(db.z),Mathf.Abs(dc.z))));
                if(Intersects(a,b,c,extent+pad)){
                    bool hit=false;
                    if(!Adaptive){conflicts++;continue;}
                    const int steps=256;
                    var size=old.half+Vector3.one*(arc/steps+.0011f);
                    for(int j=0;j<steps;j++){
                        float f=(float)j/steps;
                        var rot=Quaternion.Inverse(Quaternion.Slerp(old.rotation,now.rotation,f))*old.rotation;
                        var delta=Mathf.Max(da.magnitude,Mathf.Max(db.magnitude,dc.magnitude))/steps;
                        if(Intersects(rot*(a+da*f),rot*(b+db*f),rot*(c+dc*f),size+Vector3.one*delta)){
                            hit=true;break;
                        }
                    }
                    if(hit) conflicts++;
                    Audit("fine-test\t"+currentLine+"\t"+Time.frameCount+"\t"+box.GetInstanceID()+"\t"+hit);
                }
            }
        }
        Audit("skin-interval\t"+currentLine+"\t"+Time.frameCount+"\t"+box.GetInstanceID()+
              "\t"+skin.GetInstanceID()+"\t"+conflicts);
    }
    void SkinProbe(Vector3[] vertices,int[] triangles,SkinnedMeshRenderer skin,int[] group){
        if(!ProbeEnabled || initialBoxes.Count==0)return;
        foreach(var item in initialBoxes){
            var box=item.Key;
            if(!box || !box.enabled || !box.gameObject.activeInHierarchy)continue;
            bool moved=!box.transform.localToWorldMatrix.Equals(item.Value);
            if(Refined)Interval(box,skin,vertices,triangles,moved);
            if(!moved)continue;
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
                    if(Intersects(a,b,c,h)){
                        if(Adaptive && count==0)Audit("region\t"+currentLine+"\t"+Time.frameCount+"\t"+box.GetInstanceID()+"\t"+landmarks[group[triangles[i]]]);
                        count++;
                    }
                }
            }
            Audit("skin-box\t"+currentLine+"\t"+tick+"\t"+Time.frameCount+"\t"+box.GetInstanceID()+
                  "\t"+skin.GetInstanceID()+"\t"+count+"\t"+V(world.min)+"\t"+V(world.max));
        }
    }
}
