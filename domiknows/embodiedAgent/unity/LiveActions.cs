// Diagnostic fixtures for the reconstructed scene only. Each recipe advances
// inside the active player's coroutine using the original object instances.
using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;
using StoryGenerator.Recording;
using StoryGenerator.Utilities;

public sealed partial class Observer {
    static readonly HashSet<string> receipts=new HashSet<string>();
    static string actionRequest;
    static IEnumerator RunLive(string spec, Recorder recorder) {
        var fields=spec.Split(' ');
        int step=int.Parse(fields[0]);
        string verb=fields[1].Substring(5).Split(':')[0];
        var ids=new int[fields.Length-2];
        for(int i=0;i<ids.Length;i++)ids[i]=int.Parse(fields[i+2]);
        var plan=Plan();
        if(plan.Length<=step || step<0){
            recorder.Error=new ExecutionError("Stale actuator binding");yield break;
        }
        var token=plan[step].Split('\t')[4];
        if(actionRequest!=token){
            receipts.Clear();
            actionRequest=token;
        }
        if(receipts.Contains(spec))yield break;
        Audit("live-start\t"+spec);
        var rig=new LiveTool();
        var driver=new ActionDriver(rig);
        bool? result=null;
        bool started;
        using(var query=new HeldQuery(ids))started=driver.Begin(step,verb,ids,160);
        if(started){
            for(int i=0;i<160 && !result.HasValue;i++){
                yield return new WaitForFixedUpdate();
                Physics.SyncTransforms();
                using(var query=new HeldQuery(ids,verb=="PUTON" && Interactions)){
                    rig.Advance();
                    result=driver.Step();
                }
            }
        }
        rig.RestorePose();
        Audit("live-end\t"+spec+"\t"+rig.Measurements());
        if(result!=true){
            recorder.Error=new ExecutionError("Live actuator blocked: "+spec+" "+rig.failure);
            yield break;
        }
        receipts.Add(spec);
        Audit("drive-complete\t"+spec+"\t"+rig.Measurements());
        // Leave the fixed-update loop before the observer freezes the checkpoint.
        yield return null;
    }

    // The player disables grasped colliders. Restore their exact shapes only
    // for synchronous queries. Never yield or advance dynamics in this scope.
    sealed class HeldQuery : IDisposable {
        readonly List<Collider> changed=new List<Collider>();
        readonly List<Rigidbody> bodies=new List<Rigidbody>();
        // Disabled animated meshes can have empty bounds even after SyncTransforms.
        // For those, issue synchronous queries against the original mesh at its
        // measured world transform. No proxy survives the current query.
        static readonly Dictionary<Collider,Transform> queryOwners=new Dictionary<Collider,Transform>();
        public static IEnumerable<MeshCollider> Surfaces(Transform owner){
            foreach(var pair in queryOwners){
                var mesh=pair.Key as MeshCollider;
                if(pair.Value==owner && mesh && !mesh.convex && mesh.sharedMesh.isReadable)
                    yield return mesh;
            }
        }
        readonly List<Collider> mirrors=new List<Collider>();
        public static bool Owns(Collider c,Transform owner){
            Transform original;
            return c.transform==owner || c.transform.IsChildOf(owner) ||
                (queryOwners.TryGetValue(c,out original) && original==owner);
        }
        public static bool Measured(Transform owner,ref Bounds bounds){
            bool found=false;
            foreach(var pair in queryOwners){
                if(pair.Value!=owner)continue;
                if(!found)bounds=pair.Key.bounds;else bounds.Encapsulate(pair.Key.bounds);
                found=true;
            }
            return found;
        }
        public HeldQuery(int[] ids,bool wearing=false){
            foreach(int id in ids){
                var obj=Instance(id);
                if(!obj || (!wearing && !LiveTool.Held(obj)))continue;
                foreach(var body in obj.GetComponentsInChildren<Rigidbody>()){
                    if(body.detectCollisions)continue;
                    bodies.Add(body);
                    body.detectCollisions=true;
                }
                foreach(var c in obj.GetComponentsInChildren<Collider>()){
                    if(c.enabled || c.isTrigger)continue;
                    changed.Add(c);
                    c.enabled=true;
                }
            }
            if(changed.Count+bodies.Count>0)Physics.SyncTransforms();
            if(Environment.GetEnvironmentVariable("VH_DETAIL")!="1")return;
            foreach(int id in ids){
                var obj=Instance(id);
                if(!obj || !LiveTool.Held(obj))continue;
                foreach(var c in obj.GetComponentsInChildren<MeshCollider>()){
                    if(c.isTrigger || !c.sharedMesh || !c.enabled || c.bounds.size.sqrMagnitude>1e-10f)continue;
                    var tr=c.transform;
                    var clone=new GameObject("HeldMeshQuery");
                    clone.transform.position=tr.position;clone.transform.rotation=tr.rotation;
                    clone.transform.localScale=tr.lossyScale;
                    var m=clone.AddComponent<MeshCollider>();
                    mirrors.Add(m);
                    m.convex=c.convex;m.sharedMesh=c.sharedMesh;
                    bool exact=true;
                    for(int j=0;j<16;j++)
                        if(Mathf.Abs(clone.transform.localToWorldMatrix[j]-tr.localToWorldMatrix[j])>.00001f)exact=false;
                    Physics.SyncTransforms();
                    if(!exact || m.bounds.size.sqrMagnitude<1e-10f){m.enabled=false;continue;}
                    queryOwners.Add(m,obj);
                    Audit("held-mesh-query\t"+id+"\t"+c.GetInstanceID()+"\t"+Vec27(m.bounds.size));
                }
            }
        }
        public void Dispose(){
            foreach(var m in mirrors){
                queryOwners.Remove(m);m.enabled=false;UnityEngine.Object.Destroy(m.gameObject);
            }
            foreach(var c in changed)if(c)c.enabled=false;
            foreach(var body in bodies)if(body)body.detectCollisions=false;
            if(changed.Count+bodies.Count>0)Physics.SyncTransforms();
        }
    }

    sealed partial class LiveTool : IActionRig {
        public string failure="unavailable";
        string verb, phase;
        int index,ticks,strokes,keys;
        Transform source,target;
        Transform trackedHead,trackedNeck;
        Quaternion rest,neckRest;
        public void RestorePose(){
            if(trackedNeck)trackedNeck.localRotation=neckRest;
            if(trackedHead){trackedHead.localRotation=rest;Physics.SyncTransforms();}
        }
        NavMeshAgent agent;
        Vector3 last,probeDirection;
        float patch;
        float reservoir=20f,spill,discharged;
        float volume,drain,travel,soil=1f,residue=1f,water=0,wetness=1f,press,angle;
        bool contact,aligned,ready,blocked;
        float reach;
        public string Measurements(){
            return phase+"\t"+failure+"\t"+reach+"\t"+volume+"\t"+drain+"\t"+soil+"\t"+residue+
                "\t"+wetness+"\t"+travel+"\t"+strokes+"\t"+press+"\t"+keys+"\t"+ticks+"\t"+reservoir+"\t"+spill+"\t"+discharged;
        }
        public static bool Held(Transform obj){
            for(var t=obj.parent;t;t=t.parent)
                if(t.name=="Wrist_R" || t.name=="Wrist_L")return true;
            return false;
        }
        static bool BoundsOf(Transform obj,out Bounds bounds){
            bounds=new Bounds();
            bool found=HeldQuery.Measured(obj,ref bounds);
            foreach(var c in obj.GetComponentsInChildren<Collider>()){
                if(!c.enabled || c.isTrigger || c.bounds.size.sqrMagnitude<1e-10f)continue;
                if(!found)bounds=c.bounds; else bounds.Encapsulate(c.bounds);
                found=true;
            }
            return found;
        }
        bool Stop(string why){failure=why;blocked=true;return false;}
        public bool Bind(int op,string action,int[] ids){
            index=op;verb=action;
            if(ids.Length==0 || action=="LIE" || ((action=="PUTOFF" || action=="PUTON") && !Interactions))
                return Stop("no tracked wearable or supported body pose");
            source=Instance(ids[0]);target=Instance(ids[ids.Length-1]);
            agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
            if(!source || !target || !agent)return Stop("unbound object");
            if((verb=="SQUEEZE" || verb=="POUR") && !Held(source))return Stop("source not held");
            if(verb=="READ" && !Held(target))return Stop("reading target not held");
            Bounds b;
            if(!BoundsOf(target,out b))return Stop("no target collider");
            if(verb=="PUTON" || verb=="PUTOFF"){
                var item=Identify(target);
                if(item==null || item.id!=ids[0])return Stop("unbound wearable");
                if(verb=="PUTON" && item.class_name=="glasses"){
                    if(!BindEyewear(ids[0],b))return false;
                }else if(!BindClothing(item.class_name,ids[0],b))return false;
            }
            reach=Vector3.Distance(b.ClosestPoint(agent.transform.position+Vector3.up*1.1f),agent.transform.position+Vector3.up*1.1f);
            if(reach>1.3f)return Stop("out of reach");
            if((verb=="OPEN" || verb=="CLOSE") && !BindFlap(b))return false;
            if(verb=="TYPE" && !BindKeyboard(b))return false;
            failure="waiting";ready=true;
            return true;
        }
        public bool StartMotion(string name){
            phase=name;ticks=0;
            Audit("live-motion\t"+index+"\t"+phase);
            return ready;
        }
        public void StopMotion(){}
        public bool Commit(int op){
            if(op!=index || blocked || !ready)return false;
            failure="complete";
            return true;
        }

        Transform removalHand;
        bool graspContact;
        bool BindClothing(string kind,int id,Bounds box){
            HumanBodyBones site;
            switch(kind.Replace("_","")){
            case "clothespants":site=HumanBodyBones.Hips;break;
            case "clothesshirt":site=HumanBodyBones.Chest;break;
            case "headset":site=HumanBodyBones.Head;break;
            default:return Stop("wearable proxy lacks fit geometry");
            }
            foreach(var actor in agent.GetComponentsInChildren<Animator>()){
                if(!actor.isHuman)continue;
                wearHead=actor.GetBoneTransform(site);
                if(wearHead)break;
            }
            if(!wearHead || box.size.magnitude<.09f || box.size.magnitude>1.3f)return Stop("invalid wearable geometry");
            wearId=id;
            if(verb=="PUTOFF"){
                if(target.parent!=wearHead || Held(target) || box.SqrDistance(wearHead.position)>.04f)
                    return Stop("no original worn attachment");
                wearOffset=wearHead.InverseTransformPoint(box.center);
                foreach(var wrist in agent.GetComponentsInChildren<Transform>()){
                    if(wrist.name!="Wrist_R" && wrist.name!="Wrist_L")continue;
                    bool busy=false;
                    foreach(var part in wrist.GetComponentsInChildren<Transform>())
                        if(Identify(part)!=null){busy=true;break;}
                    if(!busy && box.SqrDistance(wrist.position)<.0004f){removalHand=wrist;break;}
                }
                if(!removalHand)return Stop("no free wrist in contact");
            }else{
                if(!Held(target))return Stop("item not grasped");
                foreach(Transform child in wearHead){
                    var other=Identify(child);
                    if(other!=null && other.class_name==kind)return Stop("occupied attachment");
                }
                wearOffset=Vector3.zero;
            }
            Audit("body-binding\t"+id+"\t"+kind+"\t"+site+"\t"+Vec27(box.size));
            return true;
        }
        void RemoveWearable(Bounds b){
            if(!removalHand || !wearHead){Stop("lost wearable tracking");return;}
            if(phase=="grasp"){
                foreach(var shape in target.GetComponentsInChildren<Collider>())
                    if(shape.enabled && !shape.isTrigger &&
                       Vector3.Distance(shape.ClosestPoint(removalHand.position),removalHand.position)<.012f)
                        graspContact=true;
            }else if(phase=="detach" && graspContact && Worn()){
                target.SetParent(removalHand,true);
                Physics.SyncTransforms();
            }else if(phase=="remove"){
                if(!Held(target) || target.parent!=removalHand){Stop("lost wearable grip");return;}
                var delta=Vector3.ClampMagnitude(removalHand.position-b.center,.01f);
                foreach(var c in Physics.OverlapBox(b.center+delta,b.extents,Quaternion.identity,~0,QueryTriggerInteraction.Ignore))
                    if(!c.transform.IsChildOf(target) && !c.transform.IsChildOf(agent.transform)){
                        Stop("wearable route blocked");return;
                    }
                target.position+=delta;
                Physics.SyncTransforms();
            }
        }
        Transform wearHead;
        int wearId;
        Vector3 wearOffset;
        bool BindEyewear(int id,Bounds b){
            var n=Identify(target);
            Audit("wear-bind\t"+id+"\t"+Held(target)+"\t"+target.name+"\t"+Vec27(b.size)+"\t"+(target.parent?target.parent.name:"-"));
            if(!Held(target) || n==null || n.id!=id || n.class_name!="glasses" ||
               !target.name.Contains("Sunglasses"))
                return Stop("no held eyewear");
            // Use the physical frame dimensions. The world AABB expands when
            // the hand turns and is unsuitable for checking the frame size.
            var frame=target.GetComponentInChildren<BoxCollider>();
            if(!frame || Vector3.Scale(frame.size,frame.transform.lossyScale).magnitude>.35f)
                return Stop("unverified eyewear dimensions");
            foreach(var actor in agent.GetComponentsInChildren<Animator>()){
                if(!actor.isHuman)continue;
                wearHead=actor.GetBoneTransform(HumanBodyBones.Head);
                if(wearHead)break;
            }
            if(!wearHead)return Stop("no tracked head");
            foreach(var child in wearHead.GetComponentsInChildren<Transform>())
                if(child.name.Contains("Glasses") || child.name.Contains("Sunglasses"))
                    return Stop("eyewear site occupied");
            wearId=id;
            wearOffset=wearHead.InverseTransformPoint(wearHead.position+agent.transform.forward*.085f+Vector3.up*.085f);
            Audit("wear-site\t"+id+"\t"+Vec27(wearHead.position)+"\t"+Vec27(b.center));
            return true;
        }
        bool Worn(){
            Bounds b;
            return wearHead && target.parent==wearHead && !Held(target) && BoundsOf(target,out b)
                && Vector3.Distance(b.center,wearHead.TransformPoint(wearOffset))<.012f;
        }
        void FitEyewear(Bounds b){
            var site=wearHead.TransformPoint(wearOffset);
            if(phase=="align_wearable"){
                if(!Held(target) || (site-b.center).magnitude>.95f){Stop("eyewear out of reach");return;}
                var next=Vector3.MoveTowards(b.center,site,.025f);
                foreach(var c in Physics.OverlapBox(next,b.extents,Quaternion.identity,~0,QueryTriggerInteraction.Ignore)){
                    if(c.transform==target || c.transform.IsChildOf(target) || c.transform.IsChildOf(agent.transform))continue;
                    Stop("eyewear obstructed");return;
                }
                target.position+=next-b.center;
                Physics.SyncTransforms();
                aligned=Vector3.Distance(next,site)<.001f;
            }else if(phase=="attach"){
                if(!Held(target) || Vector3.Distance(site,b.center)>.012f){Stop("lost alignment");return;}
                target.SetParent(wearHead,true);
                target.rotation=Quaternion.LookRotation(agent.transform.forward,Vector3.up);
                Physics.SyncTransforms();
                if(!BoundsOf(target,out b)){Stop("lost frame");return;}
                target.position+=site-b.center;
                Physics.SyncTransforms();
            }else if(Worn() && ticks==5)Audit("wear-verified\t"+wearId+"\t"+Vec27(b.center)+"\t"+Vec27(site));
        }
        // Surface probe at the wrist tool. Only the first solid collider counts.
        bool Probe(Bounds b,float offset,out Vector3 hit){
            hit=Vector3.zero;
            // A dispenser may occupy the middle of a plate. Select an exposed
            // strip once, then keep the same direction and strip for the stroke.
            bool locked=probeDirection.sqrMagnitude>.5f;
            foreach(var dir in locked?new[]{probeDirection}:new[]{Vector3.up,(agent.transform.position+Vector3.up*1.2f-b.center).normalized,
                        target.up,-target.up,target.forward,-target.forward,target.right,-target.right,Vector3.down}){
                Vector3 side=Vector3.Cross(Mathf.Abs(dir.y)>.9f?Vector3.forward:Vector3.up,dir).normalized;
                var axis=new Vector3(Mathf.Abs(dir.x),Mathf.Abs(dir.y),Mathf.Abs(dir.z));
                var across=Vector3.Cross(dir,side);
                var radius=Vector3.Dot(new Vector3(Mathf.Abs(across.x),Mathf.Abs(across.y),Mathf.Abs(across.z)),b.extents);
                foreach(float strip in locked?new[]{patch}:new[]{0f,.6f,-.6f,.35f,-.35f}){
                    Vector3 start=b.center+side*offset+across*(strip*radius)+dir*(Vector3.Dot(axis,b.extents)+.01f);
                    if(SelectionRecovery && Held(target)){
                        // Seed the probe just outside the real surface. Still
                        // require an unobstructed first hit in the full scene.
                        foreach(var shape in target.GetComponentsInChildren<Collider>()){
                            if(!shape.enabled || shape.isTrigger)continue;
                            RaycastHit surface;
                            if(!shape.Raycast(new Ray(start,-dir),out surface,b.extents.magnitude+.055f))continue;
                            start=surface.point+dir*.006f;
                            break;
                        }
                    }
                    if(Physics.CheckSphere(start,.002f,~0,QueryTriggerInteraction.Ignore))continue;
                    RaycastHit first;
                    if(Physics.Raycast(start,-dir,out first,b.extents.magnitude+.055f,~0,QueryTriggerInteraction.Ignore)
                       && HeldQuery.Owns(first.collider,target)){
                        if(!locked && verb=="WIPE"){
                            // Check the whole strip before committing to a stroke.
                            float span=Mathf.Min(.025f,Mathf.Min(b.extents.x,b.extents.z)*.5f);
                            Vector3 previous=first.point;
                            bool continuous=true;
                            for(int k=0;k<=20;k++){
                                RaycastHit sample;
                                Vector3 origin=start+side*(span*(.1f*k-1f)-offset);
                                if(Physics.CheckSphere(origin,.002f,~0,QueryTriggerInteraction.Ignore) ||
                                   !Physics.Raycast(origin,-dir,out sample,b.extents.magnitude+.055f,~0,QueryTriggerInteraction.Ignore) ||
                                   !HeldQuery.Owns(sample.collider,target) || Vector3.Distance(previous,sample.point)>.07f){
                                    continuous=false;break;
                                }
                                previous=sample.point;
                            }
                            if(!continuous)continue;
                            Audit("continuous-wipe\t"+index+"\t"+Vec27(dir)+"\t"+strip);
                        }
                        probeDirection=dir;patch=strip;hit=first.point;return true;
                    }
                }
            }
            return false;
        }
        // Metered attachment from the held source to a receiver-mounted
        // collection port. Check each gravity parcel against Unity colliders.
        Vector3 relativePort;
        float tipHeight=.075f;
        bool PathClear(Bounds b){
            if(Interactions && phase=="aim"){
                Bounds src;
                if(BoundsOf(source,out src))Audit("port-test\t"+Vec27(src.center)+"\t"+Vec27(b.center)+"\t"+Vec27(b.size));
            }
            // A tilted held plate can have an empty region above its bounds
            // center. Aim at measured upward faces, then keep the chosen port.
            if(phase=="aim" && Held(target) && Environment.GetEnvironmentVariable("VH_METER")=="1"){
                foreach(var c in HeldQuery.Surfaces(target)){
                    var vertices=c.sharedMesh.vertices;
                    var triangles=c.sharedMesh.triangles;
                    for(int j=0;j<triangles.Length;j+=3){
                        var a=c.transform.TransformPoint(vertices[triangles[j]]);
                        var l=c.transform.TransformPoint(vertices[triangles[j+1]]);
                        var r=c.transform.TransformPoint(vertices[triangles[j+2]]);
                        var normal=Vector3.Cross(l-a,r-a).normalized;
                        if(normal.y<.3f)continue;
                        var center=(a+l+r)/3f;
                        var offset=center-b.center-Vector3.up*b.extents.y;
                        if(!TestPort(b,offset))continue;
                        Audit("selected-face\t"+index+"\t"+j+"\t"+Vec27(center)+"\t"+Vec27(normal));
                        relativePort=offset;
                        return true;
                    }
                }
            }
            if(!SelectionRecovery || phase!="aim")return TestPort(b,relativePort);
            var receiver=Receivers?Identify(target):null;
            bool basin=receiver!=null && receiver.class_name=="sink" && Instance(receiver.id)==target;
            foreach(float height in basin?new[]{.075f,.26f,.32f,.38f}:new[]{.075f})
            foreach(float x in new[]{0f,.45f,-.45f,.75f,-.75f})
            foreach(float z in new[]{0f,.45f,-.45f,.75f,-.75f}){
                tipHeight=height;
                var offset=Vector3.Scale(b.extents,new Vector3(x,0,z));
                if(!TestPort(b,offset))continue;
                if(basin)Audit("meter-height\t"+receiver.id+"\t"+tipHeight);
                relativePort=offset;
                return true;
            }
            return false;
        }
        bool RejectPort(Vector3 offset,string reason){
            if(phase=="aim" && SelectionRecovery)
                Audit("port-rejected\t"+index+"\t"+Vec27(offset)+"\t"+reason);
            return false;
        }
        bool TestPort(Bounds b,Vector3 offset){
            Bounds a;
            if(!Held(source) || !BoundsOf(source,out a))return RejectPort(offset,"unbound source");
            Vector3 port=b.center+offset+Vector3.up*b.extents.y;
            Vector3 tip=port+Vector3.up*tipHeight;
            Vector3 delta=tip-a.center;
            if(delta.magnitude>1.15f || delta.sqrMagnitude<.0001f)return RejectPort(offset,"range "+delta.magnitude);
            if(!ClearSegment(a.center,tip)){
                if(!SelectionRecovery)return false;
                bool clear=false;
                foreach(float lift in new[]{.03f,.12f,.20f}){
                    var bend=new Vector3(a.center.x,Mathf.Max(a.center.y,tip.y)+lift,a.center.z);
                    if(Vector3.Distance(bend,a.center)+Vector3.Distance(bend,tip)>1.15f ||
                        Physics.CheckSphere(bend,.002f,~0,QueryTriggerInteraction.Ignore) ||
                        !ClearSegment(a.center,bend) || !ClearSegment(bend,tip))continue;
                    clear=true;break;
                }
                if(!clear)return RejectPort(offset,"approach obstructed");
            }
            if(Physics.CheckSphere(tip,.002f,~0,QueryTriggerInteraction.Ignore))return RejectPort(offset,"tip occupied");
            // Integrate a gravity parcel with continuous segment tests. The
            // receiver port captures over its top surface, not arbitrary sides.
            Vector3 p=tip,velocity=Vector3.zero;
            var sink=Interactions ? Identify(target) : null;
            bool plane=sink!=null && sink.class_name=="sink" && b.size.y<.00001f &&
                b.size.x>.1f && b.size.z>.1f && Instance(sink.id)==target;
            for(int i=0;i<60;i++){
                velocity+=Physics.gravity*.01f;
                Vector3 move=velocity*.01f;
                bool crossing=plane && p.y>=port.y && p.y+move.y<=port.y;
                if(crossing)move=port-p;
                RaycastHit first;
                if(Physics.Raycast(p,move.normalized,out first,move.magnitude,~0,QueryTriggerInteraction.Ignore)){
                    if(!HeldQuery.Owns(first.collider,target))return RejectPort(offset,"intercept "+first.collider.name);
                    if(first.normal.y<.3f)return RejectPort(offset,"surface "+first.normal.y);
                    Audit("parcel-hit\t"+index+"\t"+Vec27(tip)+"\t"+Vec27(first.point));
                    return true;
                }
                // A zero-thickness basin mesh can be authored with downward
                // normals. Probe that same face from below only after checking
                // every segment on the way down for obstructions.
                if(crossing){
                    foreach(var face in target.GetComponentsInChildren<MeshCollider>()){
                        if(!face.enabled || face.isTrigger || face.bounds.size.y>.00001f)continue;
                        RaycastHit underside;
                        if(!face.Raycast(new Ray(port-Vector3.up*.005f,Vector3.up),out underside,.01f) ||
                           Vector3.Distance(port,underside.point)>.0001f || Mathf.Abs(underside.normal.y)<.99f)continue;
                        Audit("basin-crossing\t"+sink.id+"\t"+Vec27(underside.point)+"\t"+Vec27(underside.normal));
                        Audit("parcel-hit\t"+index+"\t"+Vec27(tip)+"\t"+Vec27(underside.point));
                        return true;
                    }
                    return false;
                }
                p+=move;
            }
            return RejectPort(offset,"miss");
        }
        bool ClearSegment(Vector3 start,Vector3 end){
            var delta=end-start;
            foreach(var h in Physics.RaycastAll(start,delta.normalized,delta.magnitude,~0,QueryTriggerInteraction.Ignore)){
                if(!HeldQuery.Owns(h.collider,source)){
                    if(Receivers && phase=="aim")Audit("hose-block\t"+h.collider.name+"\t"+Vec27(h.point));
                    return false;
                }
            }
            return true;
        }
        public void Advance(){
            ticks++;
            Bounds b;
            if(!source || !target || !agent || !BoundsOf(target,out b)){Stop("lost instance");return;}
            Vector3 hit;
            switch(verb){
            case "PUTON":FitEyewear(b);break;
            case "PUTOFF":RemoveWearable(b);break;
            case "OPEN":case "CLOSE":Fold();break;
            case "TYPE":PressKey();break;
            case "POUR":
                if(phase=="aim"){
                    aligned=PathClear(b);
                    if(!aligned){Stop("no clear metering route");return;}
                }
                if(phase=="tilt" || phase=="dispense"){
                    angle=Mathf.Min(65f,angle+5f);
                    if(angle>=60f && discharged<5f){
                        reservoir-=.5f;discharged+=.5f;
                        if(PathClear(b))volume+=.5f;
                        else {spill+=.5f;Stop("parcel lost");return;}
                    }
                }
                if(phase=="upright")angle=Mathf.Max(0,angle-5f);
                break;
            case "SQUEEZE":
                if(!Held(source)){Stop("dispenser released");return;}
                if(phase=="compress"){press+=.001f;volume=press*250f;reservoir=20f-volume;}
                else press=Mathf.Max(0,press-.001f);
                break;
            case "SCRUB":case "WIPE":
                if(phase=="withdraw"){contact=false;return;}
                float span=Mathf.Min(.025f,Mathf.Min(b.extents.x,b.extents.z)*.5f);
                float slide=span*(2* Mathf.PingPong(ticks*.1f,1)-1);
                if(!Probe(b,slide,out hit)){Stop("lost surface contact");return;}
                if(contact){
                    float dx=Vector3.Distance(hit,last);
                    if(dx>.07f){Stop("discontinuous contact");return;}
                    travel+=dx;
                    if(ticks%10==0 && travel>=(strokes+1)*span)strokes++;
                    wetness=Mathf.Max(0,1-travel/.075f);
                }
                last=hit;contact=true;
                break;
            case "WASH":case "RINSE":
                if(phase=="drain"){drain=water;return;}
                if(!Probe(b,0,out hit)){Stop("spray missed");return;}
                water+=.5f;
                if(phase=="wash")soil=Mathf.Max(0,soil-.05f);
                if(phase=="rinse")residue=Mathf.Max(0,residue-.05f);
                break;
            case "PUSH":
                if(phase=="retract"){press=Mathf.Max(0,press-.001f);contact=press>0;return;}
                if(!Probe(b,0,out hit)){Stop("press missed");return;}
                contact=true;
                if(phase=="press"){
                    press+=.001f;
                    if(press>=.005f)keys++;
                }
                break;
            case "READ":
                foreach(var actor in UnityEngine.Object.FindObjectsOfType<Animator>()){
                    if(!actor.isHuman)continue;
                    var head=actor.GetBoneTransform(HumanBodyBones.Head);
                    if(!head)continue;
                    var gaze=b.center-head.position;
                    if(SelectionRecovery && gaze.magnitude>.15f && gaze.magnitude<.95f){
                        if(!trackedHead){trackedHead=head;rest=head.localRotation;}
                        head.localRotation=rest;
                        // Humanoid bone axes are rig-specific. Calibrate neutral
                        // forward from the actor and articulate the separate neck
                        // joint only when it is a real parent of the head.
                        if(trackedNeck)trackedNeck.localRotation=neckRest;
                        var forward=Interactions ? agent.transform.forward : head.forward;
                        var axis=head.InverseTransformDirection(forward);
                        var neck=Interactions ? actor.GetBoneTransform(HumanBodyBones.Neck) : null;
                        if(neck && neck!=head && head.IsChildOf(neck)){
                            if(!trackedNeck){trackedNeck=neck;neckRest=neck.localRotation;}
                            var neckGoal=Vector3.RotateTowards(forward,gaze.normalized,12f*Mathf.Deg2Rad,0f);
                            neck.rotation=Quaternion.FromToRotation(forward,neckGoal)*neck.rotation;
                            forward=head.TransformDirection(axis);
                            gaze=b.center-head.position;
                        }
                        var direction=Vector3.RotateTowards(forward,gaze.normalized,50f*Mathf.Deg2Rad,0f);
                        head.rotation=Quaternion.FromToRotation(forward,direction)*head.rotation;
                        Physics.SyncTransforms();
                        if(Interactions){
                            float error=Vector3.Angle(head.TransformDirection(axis),gaze);
                            aligned=error<35f && Visible(target,head.position,-1);
                            if(ticks==1 || ticks*Time.fixedDeltaTime>=.5f)Audit("read-view\t"+Vec27(head.position)+"\t"+Vec27(b.center)+"\t"+error+"\t"+aligned);
                            if(!aligned)ticks=0;
                            return;
                        }
                    }
                    aligned=Vector3.Angle(head.forward,gaze)<35f && Visible(target,head.position,-1);
                    if(Interactions && ticks==1)Audit("read-view\t"+Vec27(head.position)+"\t"+Vec27(b.center)+"\t"+Vector3.Angle(head.forward,gaze)+"\t"+Visible(target,head.position,-1));
                    if(!aligned)ticks=0;
                    return;
                }
                Stop("no tracked gaze");break;
            default:Stop("no actuator");break;
            }
        }
        public bool Sense(string channel){
            switch(channel){
            case "tracking_valid":return ready && !blocked;
            case "flap_open":return Mathf.Abs(Opening()-110f)<.1f;
            case "flap_closed":return Mathf.Abs(Opening())<.1f;
            case "input_ready":return terminal && cap;
            case "key_contact":return contact;
            case "input_received":return keys==1 && terminal && terminal.buffer==previous+"x";
            case "held_and_site_free":return wearHead && Held(target);
            case "held":return graspContact && removalHand;
            case "detached":return graspContact && removalHand && target.parent==removalHand;
            case "held_clear":return removalHand && target.parent==removalHand && Held(target) &&
                Vector3.Distance(target.position,wearHead.TransformPoint(wearOffset))>.1f;
            case "worn":return Worn();
            case "attached_free":return ticks>=5 && Worn();
            case "forbidden_contact":return blocked;
            case "metered_source_ready":case "dispenser_held":case "readable":
            case "tool_ready":case "water_available":case "wipe_ready":case "pushable":return ready;
            case "aligned":case "visible":return aligned;
            case "read_verified":return aligned && ticks*Time.fixedDeltaTime>=.5f;
            case "flow_started":return volume>0;
            case "dose_reached":return volume>=5f;
            case "flow_stopped":return angle==0 && press==0;
            case "mass_balanced":return volume==5f && 20f-reservoir==volume && spill==0 && aligned && angle==0;
            case "dispensed":return volume>=1;
            case "wet":return water>0;
            case "soil_removed":return soil<=0;
            case "residue_clear":return residue<=0;
            case "drained":return drain==water && water>0;
            case "contact":return contact;
            case "push_goal":return contact && press>=.005f;
            case "stroke_goal":return travel>0 && strokes>=3;
            case "surface_goal":return wetness<=0 && travel>0;
            case "clear":return !contact;
            default:return false;
            }
        }
    }
}
