// Diagnostic channel for the legacy Linux player. Never authorizes a plan.
using System;
using System.IO;
using System.Globalization;
using System.Collections.Generic;
using UnityEngine;
using StoryGenerator.Utilities;

public sealed partial class Observer : MonoBehaviour {
    static readonly Dictionary<int,EnvironmentObject> nodes = new Dictionary<int,EnvironmentObject>();
    static Observer active;
    static readonly string path = Environment.GetEnvironmentVariable("VH_TELEMETRY");
    StreamWriter writer;
    readonly MaterialControls controls = Environment.GetEnvironmentVariable("VH_CONTROL")=="1"
        ? new MaterialControls() : null;
    Collider[] parts;
    int tick;
    readonly Dictionary<int,Matrix4x4> previous = new Dictionary<int,Matrix4x4>();

    public static void Register(EnvironmentObject node) {
        if (node != null && node.transform != null) nodes[node.transform.GetInstanceID()] = node;
    }

    public static void Begin(int action, int line) {
        if (String.IsNullOrEmpty(path)) return;
        try {
            if (!active) active = new GameObject("EAI observer").AddComponent<Observer>();
            currentLine = line;
            active.Open(action, line);
        } catch (Exception e) { Debug.LogException(e); End(); }
    }

    public static void End() {
        currentLine = -1;
        if (active && active.writer != null) {
            active.writer.WriteLine("end\t" + active.tick);
            active.writer.Dispose();
            active.writer = null;
        }
    }

    static string Clean(string value) {
        return (value ?? "").Replace('\t',' ').Replace('\n',' ').Replace('\r',' ');
    }

    void Open(int action, int line) {
        if (writer == null) {
            tick = 0;
            previous.Clear(); lastPose.Clear(); lastState.Clear(); skins=null;
            writer = new StreamWriter(path, true);
            writer.WriteLine("start\t" + Time.fixedDeltaTime.ToString("R", CultureInfo.InvariantCulture));
        }
        writer.WriteLine("action\t" + line + "\t" + ((InteractionType)action).ToString());
        skins=null;
        var activeCount=UnityEngine.Object.FindObjectsOfType<Collider>().Length;
        var scene=new List<Collider>();
        foreach(var c in Resources.FindObjectsOfTypeAll<Collider>())
            if(c && c.gameObject.scene.IsValid() && c.gameObject.scene.isLoaded) scene.Add(c);
        parts=scene.ToArray();
        writer.WriteLine("inventory\t"+activeCount+"\t"+scene.Count+"\t"+Application.unityVersion);
        foreach(var mat in Resources.FindObjectsOfTypeAll<PhysicMaterial>())
            writer.WriteLine("material\t"+Clean(mat.name)+"\t"+mat.dynamicFriction+"\t"+mat.staticFriction+"\t"+mat.bounciness+"\t"+mat.frictionCombine+"\t"+mat.bounceCombine);
        foreach (var c in parts) {
            int id = c.GetInstanceID();
            var pathName="";
            var avatar=false;
            for(var a=c.transform;a!=null;a=a.parent) {
                pathName=Clean(a.name)+"#"+a.GetSiblingIndex()+"/"+pathName;
                var animator=a.GetComponent<Animator>();
                if(animator && animator.isHuman) avatar=true;
            }
            var rb=c.attachedRigidbody;
            var shared=c.sharedMaterial;
            var mesh=c as MeshCollider;
            writer.WriteLine("live\t"+id+"\t"+pathName+"\t"+c.enabled+"\t"+c.gameObject.activeInHierarchy+
                "\t"+avatar+"\t"+(shared?Clean(shared.name):"-")+"\t"+(rb?rb.mass.ToString():"-")+
                "\t"+(mesh && mesh.sharedMesh?Clean(mesh.sharedMesh.name):"-")+"\t"+c.transform.localPosition.ToString("F7")+
                "\t"+c.transform.localRotation.ToString("F7")+"\t"+c.transform.localScale.ToString("F7"));
            if (previous.ContainsKey(id)) continue;
            Shape(c);
            if(tick==0 && Detailed)Surface(c,id);
            EnvironmentObject owner = null;
            for (var t = c.transform; t != null; t = t.parent) {
                EnvironmentObject found;
                if (nodes.TryGetValue(t.GetInstanceID(), out found) && found.transform == t) {
                    owner = found;
                    break;
                }
            }
            if(avatar && c.GetComponent<Animator>() && c.GetComponent<Animator>().isHuman) {
                writer.WriteLine("part\t"+id+"\t-2\tavatar\t"+Clean(c.name)+"\t"+c.GetType().Name+"\t"+c.isTrigger+"\t"+c.gameObject.layer);
                continue;
            }
            writer.WriteLine("part\t" + id + "\t" + (owner == null ? -1 : owner.id) + "\t" +
                Clean(owner == null ? "" : owner.class_name) + "\t" + Clean(c.name) + "\t" +
                c.GetType().Name + "\t" + c.isTrigger + "\t" + c.gameObject.layer);
        }
        Stance(line,((InteractionType)action).ToString());
        StartProbe(line);
        if(controls!=null) controls.Test(writer);
        Sample("boundary");
        Monitor("action");
    }

    static bool Convex(Collider c) {
        return c is BoxCollider || c is SphereCollider || c is CapsuleCollider ||
               (c is MeshCollider && ((MeshCollider)c).convex);
    }

    static string V(Vector3 v) {
        return v.ToString("F7").Replace(" ", "");
    }

    void Shape(Collider c) {
        string data = "missing";
        if(c is MeshCollider && !((MeshCollider)c).sharedMesh && c.bounds.size.sqrMagnitude==0f) data="empty";
        try {
            if (c is BoxCollider) {
                var b=(BoxCollider)c;
                data="box\t"+V(b.center)+"\t"+V(b.size);
            } else if (c is CapsuleCollider) {
                var b=(CapsuleCollider)c;
                data=String.Format(CultureInfo.InvariantCulture,"capsule\t{0}\t{1:R}\t{2:R}\t{3}",
                    V(b.center),b.radius,b.height,b.direction);
            } else if (c is SphereCollider) {
                var b=(SphereCollider)c;
                data="sphere\t"+V(b.center)+"\t"+b.radius.ToString("R",CultureInfo.InvariantCulture);
            } else if (c is MeshCollider) {
                var b=(MeshCollider)c;
                var mesh=b.sharedMesh;
                if(mesh && mesh.isReadable) {
                    using(var stream=new MemoryStream()) {
                        var w=new BinaryWriter(stream);
                        var points=mesh.vertices;
                        w.Write(points.Length);
                        foreach(var p in points) { w.Write(p.x); w.Write(p.y); w.Write(p.z); }
                        foreach(int j in mesh.triangles) w.Write(j);
                        w.Flush();
                        data=(b.convex?"convex":"mesh")+"\t"+Convert.ToBase64String(stream.ToArray());
                    }
                }
            }
        } catch(Exception) { data="missing"; }
        var parent=c.transform.parent;
        writer.WriteLine("shape\t"+c.GetInstanceID()+"\t"+(parent?parent.GetInstanceID():0)+"\t"+
            (parent?Clean(parent.name):"-")+"\t"+(c.attachedRigidbody?"body":"none")+"\t"+
            (c.sharedMaterial?Clean(c.sharedMaterial.name):"-")+"\t"+data);
    }

    void Sample(string phase) {
        writer.WriteLine(phase + "\t" + tick + "\t" + Time.frameCount);
        foreach (var c in parts) {
            if (!c) continue;
            var t = c.transform;
            int id = c.GetInstanceID();
            if (!c.enabled || !c.gameObject.activeInHierarchy) {
                var pos=t.position;
                var rot=t.rotation;
                var scale=t.lossyScale;
                writer.WriteLine(String.Format(CultureInfo.InvariantCulture,
                    "disabled\t{0}\t{1:R}\t{2:R}\t{3:R}\t{4:R}\t{5:R}\t{6:R}\t{7:R}\t{8:R}\t{9:R}\t{10:R}",
                    id,pos.x,pos.y,pos.z,rot.x,rot.y,rot.z,rot.w,scale.x,scale.y,scale.z));
                // Query the carried shape without enabling collision response.
                if (!c.isTrigger && c is BoxCollider) {
                    var box=(BoxCollider)c;
                    var half=Vector3.Scale(box.size, scale)*.5f;
                    half=new Vector3(Mathf.Abs(half.x),Mathf.Abs(half.y),Mathf.Abs(half.z));
                    var center=t.TransformPoint(box.center);
                    foreach(var other in Physics.OverlapBox(center,half,rot,~0,QueryTriggerInteraction.Ignore)) {
                        Vector3 n; float d;
                        if(other!=c && Physics.ComputePenetration(c,pos,rot,other,other.transform.position,
                            other.transform.rotation,out n,out d))
                            writer.WriteLine(String.Format(CultureInfo.InvariantCulture,
                                "shadow\t{0}\t{1}\t{2:R}",id,other.GetInstanceID(),d));
                    }
                }
                continue;
            }
            Matrix4x4 old;
            var pose = t.localToWorldMatrix;
            bool known = previous.TryGetValue(id, out old);
            if (known && pose.Equals(old)) continue;
            previous[id] = pose;
            var p = t.position;
            var q = t.rotation;
            var s = t.lossyScale;
            writer.WriteLine(String.Format(CultureInfo.InvariantCulture,
                "pose\t{0}\t{1:R}\t{2:R}\t{3:R}\t{4:R}\t{5:R}\t{6:R}\t{7:R}\t{8:R}\t{9:R}\t{10:R}",
                id,p.x,p.y,p.z,q.x,q.y,q.z,q.w,s.x,s.y,s.z));
            if (c.isTrigger || (!known && tick > 0)) continue;
            var b = c.bounds;
            writer.WriteLine(String.Format(CultureInfo.InvariantCulture,
                "bounds\t{0}\t{1:R}\t{2:R}\t{3:R}\t{4:R}\t{5:R}\t{6:R}",
                id,b.min.x,b.min.y,b.min.z,b.max.x,b.max.y,b.max.z));
            foreach (var other in Physics.OverlapBox(b.center,b.extents,Quaternion.identity,~0,QueryTriggerInteraction.Ignore)) {
                if (other == c || !other.enabled) continue;
                if (!Convex(c) && !Convex(other)) {
                    writer.WriteLine("unmeasured\t"+id+"\t"+other.GetInstanceID());
                    continue;
                }
                Vector3 normal;
                float depth;
                if (Physics.ComputePenetration(c,p,q,other,other.transform.position,other.transform.rotation,out normal,out depth))
                    writer.WriteLine(String.Format(CultureInfo.InvariantCulture,
                        "overlap\t{0}\t{1}\t{2:R}\t{3:R}\t{4:R}\t{5:R}",id,other.GetInstanceID(),depth,normal.x,normal.y,normal.z));
            }
        }
        if (phase == "boundary" || tick % 25 == 0) writer.Flush();
    }

    Dictionary<int,Matrix4x4> lastPose=new Dictionary<int,Matrix4x4>();
    Dictionary<int,int> lastState=new Dictionary<int,int>();
    void Monitor(string stage) {
        if(writer==null || parts==null) return;
        foreach(var c in parts) {
            if(!c) continue;
            var t=c.transform;
            int id=c.GetInstanceID();
            var m=t.localToWorldMatrix;
            int state=(c.enabled?1:0)+(c.gameObject.activeInHierarchy?2:0);
            Matrix4x4 prior;
            if(lastPose.TryGetValue(id,out prior) && prior.Equals(m) && lastState[id]==state) continue;
            lastPose[id]=m;
            lastState[id]=state;
            writer.WriteLine("phase\t"+stage+"\t"+id+"\t"+state+"\t"+tick+"\t"+Time.frameCount+"\t"+t.position.ToString("F7")+"\t"+t.rotation.ToString("F7")+"\t"+t.lossyScale.ToString("F7"));
        }
    }
    Mesh scratch;
    SkinnedMeshRenderer[] skins;
    static readonly HumanBodyBones[] landmarks = {
        HumanBodyBones.LeftHand, HumanBodyBones.RightHand, HumanBodyBones.LeftLowerArm,
        HumanBodyBones.RightLowerArm, HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm,
        HumanBodyBones.Head, HumanBodyBones.Chest, HumanBodyBones.Hips, HumanBodyBones.LeftLowerLeg,
        HumanBodyBones.RightLowerLeg, HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot
    };
    void LateUpdate(){
        Monitor("late");
        if(writer==null || tick<1)return;
        if(!scratch) scratch=new Mesh();
        if(skins==null) skins=UnityEngine.Object.FindObjectsOfType<SkinnedMeshRenderer>();
        foreach(var skin in skins){
            if(!skin || !skin.enabled || !skin.sharedMesh)continue;
            var actor=skin.GetComponentInParent<Animator>();
            if(!actor || !actor.isHuman) continue;
            try {
                skin.BakeMesh(scratch);
                var pts=scratch.vertices;
                var triangles=scratch.triangles;
                var matrix=skin.transform.localToWorldMatrix;
                var bounds=new Bounds[landmarks.Length];
                var used=new bool[landmarks.Length];
                var anchors=new Vector3[landmarks.Length];
                for(int j=0;j<anchors.Length;j++){
                    var t=actor.GetBoneTransform(landmarks[j]);
                    anchors[j]=t?t.position:actor.transform.position;
                }
                // Group whole triangles, including seams, so every rendered face
                // is enclosed by at least one world-space box.
                var group=new int[pts.Length];
                for(int j=0;j<pts.Length;j++){
                    var v=matrix.MultiplyPoint3x4(pts[j]);
                    pts[j]=v;
                    float best=float.MaxValue;
                    for(int k=0;k<anchors.Length;k++){
                        var delta=v-anchors[k];
                        float score=delta.sqrMagnitude;
                        if(score<best){best=score;group[j]=k;}
                    }
                }
                SkinProbe(pts,triangles,skin,group);
                for(int j=0;j<triangles.Length;j+=3){
                    int k=group[triangles[j]];
                    if(!used[k]){bounds[k]=new Bounds(pts[triangles[j]],Vector3.zero);used[k]=true;}
                    for(int n=0;n<3;n++)bounds[k].Encapsulate(pts[triangles[j+n]]);
                }
                for(int k=0;k<used.Length;k++)if(used[k])
                    writer.WriteLine("envelope\t"+tick+"\t"+Time.frameCount+"\t"+skin.GetInstanceID()+"\t"+
                        landmarks[k]+"\t"+V(bounds[k].min)+"\t"+V(bounds[k].max));
            } catch(Exception e) { writer.WriteLine("failed\t"+e.GetType().Name); }
        }
    }
    void FixedUpdate() {
        if(controls!=null) controls.Measure(writer);
        Monitor("fixed");
        if (writer == null) return;
        try { tick++; Sample("tick"); }
        catch (Exception e) { Debug.LogException(e); End(); }
    }
    void OnDestroy() {
        if(scratch) Destroy(scratch);
        if (active == this) { End(); nodes.Clear(); }
    }
}
