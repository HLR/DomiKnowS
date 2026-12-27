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
                using(var query=new HeldQuery(ids))rig.Advance();
                result=driver.Step();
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
        public static MeshCollider plate;
        public HeldQuery(int[] ids){
            foreach(int id in ids){
                var obj=Instance(id);
                if(!obj || !LiveTool.Held(obj))continue;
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

        }
        public void Dispose(){ if(plate){plate.enabled=false;UnityEngine.Object.Destroy(plate.gameObject);plate=null;}
            foreach(var c in changed)if(c)c.enabled=false;
            foreach(var body in bodies)if(body)body.detectCollisions=false;
            if(changed.Count+bodies.Count>0)Physics.SyncTransforms();
        }
    }

    sealed class LiveTool : IActionRig {
        public string failure="unavailable";
        string verb, phase;
        int index,ticks,strokes,keys;
        Transform source,target;
        Transform trackedHead;
        Quaternion rest;
        public void RestorePose(){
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
            if(HeldQuery.plate && obj.name=="Dish_plate_1"){bounds=HeldQuery.plate.bounds;return bounds.size.sqrMagnitude>0;} bounds=new Bounds();
            bool found=false;
            foreach(var c in obj.GetComponentsInChildren<Collider>()){
                if(!c.enabled || c.isTrigger)continue;
                if(!found)bounds=c.bounds; else bounds.Encapsulate(c.bounds);
                found=true;
            }
            return found;
        }
        bool Stop(string why){failure=why;blocked=true;return false;}
        public bool Bind(int op,string action,int[] ids){
            index=op;verb=action;
            if(ids.Length==0 || action=="LIE" || action=="PUTOFF" || action=="PUTON")
                return Stop("no tracked wearable or supported body pose");
            source=Instance(ids[0]);target=Instance(ids[ids.Length-1]);
            agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
            if(!source || !target || !agent)return Stop("unbound object");
            if((verb=="SQUEEZE" || verb=="POUR") && !Held(source))return Stop("source not held");
            if(verb=="TYPE")return Stop("no connected keyboard acknowledgement");
            if(verb=="READ" && !Held(target))return Stop("reading target not held");
            Bounds b;
            if(!BoundsOf(target,out b))return Stop("no target collider");
            reach=Vector3.Distance(b.ClosestPoint(agent.transform.position+Vector3.up*1.1f),agent.transform.position+Vector3.up*1.1f);
            if(reach>1.3f)return Stop("out of reach");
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
                       && (first.collider.transform==target || first.collider.transform.IsChildOf(target))){
                        probeDirection=dir;patch=strip;hit=first.point;return true;
                    }
                }
            }
            return false;
        }
        // Metered attachment from the held source to a receiver-mounted
        // collection port. Check each gravity parcel against Unity colliders.
        Vector3 relativePort;
        bool PathClear(Bounds b){
            if((!SelectionRecovery && target.name!="Dish_plate_1") || phase!="aim")return TestPort(b,relativePort);
            if(HeldQuery.plate){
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
            foreach(float x in new[]{0f,.2f,-.2f,.45f,-.45f,.75f,-.75f})
            foreach(float z in new[]{0f,.2f,-.2f,.45f,-.45f,.75f,-.75f}){
                var offset=Vector3.Scale(b.extents,new Vector3(x,0,z));
                if(!TestPort(b,offset))continue;
                relativePort=offset;
                return true;
            }
            return false;
        }
        bool TestPort(Bounds b,Vector3 offset){
            Bounds a;
            if(!Held(source) || !BoundsOf(source,out a))return false;
            Vector3 port=b.center+offset+Vector3.up*b.extents.y;
            Vector3 tip=port+Vector3.up*.075f;
            Vector3 delta=tip-a.center;
            if(phase=="aim" && offset==Vector3.zero){
                Audit("plate-state "+Held(target)+" "+target.up+" "+Vec27(b.center)+" "+Vec27(b.extents));
                foreach(var c in target.GetComponentsInChildren<Collider>()){
                    Audit("plate-collider "+c.name+" "+c.GetType()+" "+c.enabled+" "+c.isTrigger+" "+c.gameObject.layer+" "+Vec27(c.bounds.center)+" "+Vec27(c.bounds.extents));
                }
            }
            if(phase=="aim" && offset==Vector3.zero) Audit("port-probe "+a.center+" "+tip+" "+delta.magnitude+" "+target.name+" "+SelectionRecovery);
            if(delta.magnitude>1.15f || delta.sqrMagnitude<.0001f)return false;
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
                if(!clear)return false;
            }
            if(Physics.CheckSphere(tip,.002f,~0,QueryTriggerInteraction.Ignore))return false;
            // Integrate a gravity parcel with continuous segment tests. The
            // receiver port captures over its top surface, not arbitrary sides.
            Vector3 p=tip,velocity=Vector3.zero;
            for(int i=0;i<60;i++){
                velocity+=Physics.gravity*.01f;
                Vector3 move=velocity*.01f;
                RaycastHit first;
                if(Physics.Raycast(p,move.normalized,out first,move.magnitude,~0,QueryTriggerInteraction.Ignore)){
                    if(first.collider!=HeldQuery.plate && first.collider.transform!=target && !first.collider.transform.IsChildOf(target)){Audit("parcel-block "+first.collider.name);return false;}
                    if(first.normal.y<.3f){Audit("angle-block "+first.normal);return false;}
                    Audit("parcel-hit\t"+index+"\t"+Vec27(tip)+"\t"+Vec27(first.point));
                    return true;
                }
                p+=move;
            }
            return false;
        }
        bool ClearSegment(Vector3 start,Vector3 end){
            var delta=end-start;
            foreach(var h in Physics.RaycastAll(start,delta.normalized,delta.magnitude,~0,QueryTriggerInteraction.Ignore)){
                if(h.collider.transform!=source && !h.collider.transform.IsChildOf(source))return false;
            }
            return true;
        }
        public void Advance(){
            ticks++;
            Bounds b;
            if(!source || !target || !agent || !BoundsOf(target,out b)){Stop("lost instance");return;}
            Vector3 hit;
            switch(verb){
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
                        // Limit the neck to a 50 degree turn from the animated pose.
                        var direction=Vector3.RotateTowards(head.forward,gaze.normalized,50f*Mathf.Deg2Rad,0f);
                        head.rotation=Quaternion.FromToRotation(head.forward,direction)*head.rotation;
                        Physics.SyncTransforms();
                    }
                    aligned=Vector3.Angle(head.forward,gaze)<35f && Visible(target,head.position,-1);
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
