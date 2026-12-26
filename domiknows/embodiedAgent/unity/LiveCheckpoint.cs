// Legacy player only. All alternative approaches are diagnostic.
using System;
using System.IO;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;
using StoryGenerator.Utilities;
using StoryGenerator.Recording;
using StoryGenerator.CharInteraction;

public sealed partial class Observer {
 static string Vec27(Vector3 v){return v.ToString("F6");}
 static string Quat27(Quaternion v){return v.ToString("F6");}
 void Snapshot(string stage){
  if(writer==null)return;
  using(var writer=new StreamWriter(path+".state",true)){
  try {
   writer.WriteLine("checkpoint\t"+stage+"\t"+currentLine+"\t"+tick+"\t"+UnityEngine.Time.frameCount);
   foreach(var a in UnityEngine.Object.FindObjectsOfType<NavMeshAgent>())
    writer.WriteLine("navstate\t"+Vec27(a.transform.position)+"\t"+Quat27(a.transform.rotation)+"\t"+Vec27(a.velocity)+"\t"+a.isOnNavMesh);
   foreach(var a in UnityEngine.Object.FindObjectsOfType<Animator>())if(a.isHuman){
    for(int i=0;i<a.layerCount;i++){
     var s=a.GetCurrentAnimatorStateInfo(i);
     writer.WriteLine("animstate\t"+i+"\t"+s.fullPathHash+"\t"+s.normalizedTime+"\t"+a.IsInTransition(i));
    }
    for(int i=0;i<(int)HumanBodyBones.LastBone;i++){
     var b=a.GetBoneTransform((HumanBodyBones)i);
     if(b)writer.WriteLine("bonepose\t"+(HumanBodyBones)i+"\t"+Vec27(b.position)+"\t"+Quat27(b.rotation));
    }
   }
   foreach(var b in UnityEngine.Object.FindObjectsOfType<Rigidbody>())writer.WriteLine("rigidstate\t"+Clean(b.name)+"\t"+b.isKinematic+"\t"+Vec27(b.velocity)+"\t"+Vec27(b.angularVelocity));
   foreach(var n in nodes.Values) if(n!=null && n.transform && n.transform.gameObject.activeInHierarchy && n.id>=1000)
    writer.WriteLine("instancepose\t"+n.id+"\t"+n.class_name+"\t"+Vec27(n.transform.position)+"\t"+Quat27(n.transform.rotation)+"\t"+(n.transform.parent?n.transform.parent.name:"-"));
   writer.WriteLine("checkpointdone\t"+stage);
  }catch(Exception e){writer.WriteLine("snapshoterror\t"+Clean(e.Message));}
 }}
    static bool Live { get {return Recovery && Environment.GetEnvironmentVariable("VH_LIVE")=="1";} }
    static string[] commands;
    static readonly HashSet<int> deferred=new HashSet<int>();
    static string requestId;
    static int candidateId=-1;
    static string[] Plan() {
        return File.Exists(path+".steps") ? File.ReadAllLines(path+".steps") : new string[0];
    }
    static EnvironmentObject Identify(Transform t) {
        for(;t;t=t.parent) {
            EnvironmentObject n;
            if(nodes.TryGetValue(t.GetInstanceID(),out n) && n.transform==t)return n;
        }
        return null;
    }
    static Transform Instance(int id) {
        Transform found=null;
        foreach(var n in nodes.Values){
            if(n==null || n.id!=id || !n.transform || !n.transform.gameObject.activeInHierarchy) continue;
            if(found && found!=n.transform)return null;
            found=n.transform;
        }
        return found;
    }
    public static GameObject WalkTarget(GameObject obj){
        if(!Live)return obj;
        var n=obj?Identify(obj.transform):null;
        candidateId=n==null?-1:n.id;
        commands=Plan();
        if(commands.Length>0 && requestId!=commands[0].Split('\t')[4]){
            requestId=commands[0].Split('\t')[4];
            deferred.Clear();
        }
        return obj;
    }
    public static bool RoomMismatch(bool mismatch) {
        if(!Live || !mismatch || candidateId<0 || commands==null)return mismatch;
        int visits=0;
        foreach(var step in commands) {
            var a=step.Split('\t');
            if(a[1]!=candidateId.ToString())continue;
            if(a[2]=="conflict")return true;
            if(a[2]=="agreed")visits++;
        }
        if(visits==0)return true;
        Audit("room-confirmed\t"+candidateId);
        return false;
    }
    static int OpenSwitch(HandInteraction hand){
        var method=typeof(HandInteraction).GetMethod("SwitchIndex",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic |
            System.Reflection.BindingFlags.Public);
        return method==null ? -1 : (int)method.Invoke(hand,new object[]{HandInteraction.ActivationAction.Open});
    }
    public static HandInteraction ResolveSwitch(GameObject target) {
        InspectAssembly(target);
        var root=target.GetComponent<HandInteraction>();
        if(!Live || (root && OpenSwitch(root)>=0))return root;
        HandInteraction match=null;
        var owner=Identify(target.transform);
        foreach(var hand in target.GetComponentsInChildren<HandInteraction>()){
            if(!hand.enabled || owner==null || Identify(hand.transform)!=owner ||
                OpenSwitch(hand)<0)continue;
            if(match){Audit("ambiguous-switch\t"+target.name);return root;}
            match=hand;
        }
        Audit((match?"child-switch":"missing-switch")+"\t"+Clean(target.name));
        return match?match:root;
    }
    static bool Controller { get { return Environment.GetEnvironmentVariable("VH_CONTROLLER")=="1"; } }

    static void Stance(int line,string verb){
        if(!Controller || (verb!="OPEN" && verb!="CLOSE"))return;
        foreach(var actor in UnityEngine.Object.FindObjectsOfType<Animator>()){
            if(!actor.isHuman)continue;
            var hips=actor.GetBoneTransform(HumanBodyBones.Hips);
            var left=actor.GetBoneTransform(HumanBodyBones.LeftFoot);
            var right=actor.GetBoneTransform(HumanBodyBones.RightFoot);
            if(!hips || !left || !right)continue;
            Audit("stance-observed\t"+line+"\t"+verb+"\t"+hips.position.ToString("F6")+
                  "\t"+left.position.ToString("F6")+"\t"+right.position.ToString("F6"));
        }
    }

    static bool Planner { get { return Environment.GetEnvironmentVariable("VH_PLANNER")=="1"; } }
    static IEnumerable<Vector3> SightTargets(Bounds bounds,Vector3 start){
        yield return bounds.center;
        yield return Vector3.Lerp(bounds.ClosestPoint(start),bounds.center,.1f);
        if(!Planner)yield break;
        foreach(float x in new[]{-.75f,.75f})
            foreach(float y in new[]{-.75f,.75f})
                foreach(float z in new[]{-.75f,.75f})
                    yield return bounds.center+Vector3.Scale(bounds.extents,new Vector3(x,y,z));
    }
    static bool Visible(Transform target,Vector3 start,int allowed) {
        foreach(var c in target.GetComponentsInChildren<Collider>()){
            if(!c.enabled || c.isTrigger)continue;
            foreach(var aim in SightTargets(c.bounds,start)) {
                var ray=aim-start;
                if(ray.magnitude>1.3f || ray.magnitude<.001f)continue;
                if(Mounted){
                    RaycastHit first;
                    if(Physics.Raycast(start,ray.normalized,out first,ray.magnitude+.001f,~0,QueryTriggerInteraction.Ignore)
                        && (first.collider==c || first.transform.IsChildOf(target)))return true;
                }
                bool hit=false,blocked=false;
                foreach(var h in Physics.RaycastAll(start,ray.normalized,ray.magnitude+.001f,~0,QueryTriggerInteraction.Ignore)){
                    var n=Identify(h.transform);
                    if(n!=null && n.id==allowed && allowed>=0)continue;
                    if(h.collider==c || h.transform.IsChildOf(target)) hit=true;
                    else blocked=true;
                }
                if(hit && !blocked)return true;
            }
        }
        return false;
    }
    static void TryDeferred(List<Vector3> points,GameObject target,NavMeshAgent agent){
        if(!Live || commands==null || points.Count!=0)return;
        var obj=Identify(target.transform);
        if(obj==null || obj.id!=candidateId)return;
        int container=-1;
        foreach(var step in commands){
            var a=step.Split('\t');
            if(a[1]==obj.id.ToString() && int.TryParse(a[3],out container) && container>=0)break;
            container=-1;
        }
        if(container<0 || !Instance(container))return;
        var center=target.transform.position;
        foreach(var c in target.GetComponentsInChildren<Collider>())
            if(c.enabled && !c.isTrigger){center=c.bounds.center;break;}
        for(int j=0;j<24;j++)foreach(float radius in new[]{.55f,.75f,.95f}){
            var point=center+Quaternion.Euler(0,15*j,0)*Vector3.forward*radius;
            point.y=agent.nextPosition.y;
            NavMeshHit hit;
            if(!NavMesh.SamplePosition(point,out hit,.2f,agent.areaMask))continue;
            var route=new NavMeshPath();
            if(!agent.CalculatePath(hit.position,route)||route.status!=NavMeshPathStatus.PathComplete)continue;
            if(!Visible(target.transform,hit.position+Vector3.up*1.35f,container))continue;
            points.Add(hit.position);
            deferred.Add(obj.id);
            Audit("planned-after-open\t"+obj.id+"\t"+container+"\t"+hit.position);
            return;
        }
    }
    static bool CheckSight(int line) {
        if(commands==null || line<0 || line>=commands.Length)return false;
        int id;
        var a=commands[line].Split('\t');
        if(!int.TryParse(a[1],out id))return false;
        if(!deferred.Contains(id) || (a[0]!="GRAB" && a[0]!="FIND" && a[0]!="WALK"))return true;
        Physics.SyncTransforms();
        var target=Instance(id);
        var agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!target || !agent)return false;
        bool clear=false;
        foreach(float height in new[]{1.1f,1.35f,1.6f})
            if(Visible(target,agent.transform.position+Vector3.up*height,-1))clear=true;
        if(!clear)clear=ShelfView(target,agent.transform.position,true);
        Audit("live-sight\t"+line+"\t"+id+"\t"+clear);
        return clear;
    }
    // A separate diagnostic pass can route the same agent around a newly
    // opened door. Never warp a transform or ignore the container in this pass.
    static IEnumerator Reapproach(int line){
        if(Environment.GetEnvironmentVariable("VH_REAPPROACH")!="1" ||
           commands==null || line<0 || line>=commands.Length)return Empty();
        var a=commands[line].Split('\t');
        int id;
        if((a[0]!="WALK" && a[0]!="FIND") || !int.TryParse(a[1],out id) ||
           !deferred.Contains(id) || CheckSight(line))return Empty();
        return RouteToVisible(id);
    }
    static IEnumerator Empty(){yield break;}
    static bool RetryView {get{return Environment.GetEnvironmentVariable("VH_RETRY_VIEW")=="1";}}
    static IEnumerator RouteToVisible(int id){
        var target=Instance(id);
        var agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!target || !agent || !agent.isOnNavMesh)yield break;
        NavMeshPath best=null;
        float cost=float.PositiveInfinity;
        foreach(var c in target.GetComponentsInChildren<Collider>()){
            if(!c.enabled || c.isTrigger)continue;
            int rays=RetryView?72:36;
            for(int j=0;j<rays;j++)
            foreach(float radius in (RetryView?new[]{.45f,.55f,.65f,.75f,.85f,.95f,1.05f,1.15f}:new[]{.5f,.7f,.9f,1.1f})){
                var p=c.bounds.center+Quaternion.Euler(0,360f*j/rays,0)*Vector3.forward*radius;
                p.y=agent.nextPosition.y;
                NavMeshHit hit;
                if(!NavMesh.SamplePosition(p,out hit,.15f,agent.areaMask))continue;
                if(!Visible(target,hit.position+Vector3.up*1.35f,-1) &&
                   (!Planner || (!Visible(target,hit.position+Vector3.up*1.1f,-1) &&
                                 !Visible(target,hit.position+Vector3.up*1.6f,-1))) &&
                   !ShelfView(target,hit.position,false))continue;
                var route=new NavMeshPath();
                if(!agent.CalculatePath(hit.position,route)||route.status!=NavMeshPathStatus.PathComplete)continue;
                var pts=route.corners;
                if(pts.Length<2 || Vector3.Distance(pts[pts.Length-1],hit.position)>.05f)continue;
                float length=0;
                for(int i=1;i<pts.Length;i++)length+=Vector3.Distance(pts[i-1],pts[i]);
                if(RetryView){
                    // Prefer a second view with head-height visibility and
                    // enough baseline to leave the previously occluded pose.
                    if(length<.12f)continue;
                    if(!Visible(target,hit.position+Vector3.up*1.35f,-1))length+=1f;
                }
                if(length<cost){best=route;cost=length;}
            }
        }
        Audit("reroute\t"+id+"\t"+(best==null?"blocked":cost.ToString()));
        if(best==null || !agent.updatePosition)yield break;
        if(agent.hasPath){
            if((!RetryView && !ShelfSensors) || agent.pathPending || (!agent.isStopped && agent.velocity.sqrMagnitude>.0001f))yield break;
            agent.ResetPath();
        }
        bool stopped=agent.isStopped;
        float stop=agent.stoppingDistance;
        try{
            if(Controller)agent.stoppingDistance=Mathf.Min(.015f,stop);
            if(!agent.SetPath(best))yield break;
            agent.isStopped=false;
            for(int i=0;i<180 && agent.isOnNavMesh && agent.hasPath;i++){
                if(!agent.pathPending && agent.remainingDistance<=agent.stoppingDistance+.01f)break;
                yield return null;
            }
        }finally{
            if(agent && agent.isOnNavMesh){agent.ResetPath();agent.isStopped=stopped;agent.stoppingDistance=stop;}
        }
    }
    // Yield to the same MonoBehaviour enumerator. No scene reload, cloned
    // graph or replay of the preceding animation is used as a checkpoint.
    public static IEnumerator Wrap(IEnumerator action,int line,Recorder recorder){
        if(!Live || line<0)return action;
        Audit("wrap\t"+line);
        return Boundary(action,line,recorder);
    }
    // A fitted low-voltage socket or a short drawer/chair pull, at a completed approach.
    static IEnumerator Actuate(int line, Recorder recorder) {
        if(!Mounted || !File.Exists(path+".drives"))yield break;
        foreach(var spec in File.ReadAllLines(path+".drives")){
            var f=spec.Split(' ');
            if(int.Parse(f[0])!=line)continue;
            if(f[1].StartsWith("live-")){
                yield return RunLive(spec,recorder);
                if(!receipts.Contains(spec) || recorder.BreakExecution())yield break;
                continue;
            }
            var target=Instance(int.Parse(f[2]));
            var agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
            bool seen=false;
            if(target && agent)foreach(float height in new[]{1.25f,1.1f,1.6f}){
                if(Visible(target,agent.transform.position+Vector3.up*height,-1)){seen=true;break;}
            }
            if(!seen && Controller && target && agent){
                yield return RouteToVisible(int.Parse(f[2]));
                Physics.SyncTransforms();
                foreach(float h in new[]{1.1f,1.35f,1.6f})
                    if(Visible(target,agent.transform.position+Vector3.up*h,-1))seen=true;
            }
            if(!seen){
                recorder.Error=new ExecutionError("No line of sight to actuator");yield break;
            }
            var delta=agent.transform.position-target.position;delta.y=0f;
            if(delta.magnitude<.15f || delta.magnitude>1.3f){
                recorder.Error=new ExecutionError("Actuator outside reach");yield break;
            }
            var axis=delta.normalized;
            if(f[1]=="face"){
                var desired=Quaternion.LookRotation(-axis);
                bool turning=agent.updateRotation;
                agent.updateRotation=false;
                try {
                    for(int j=0;j<90 && Quaternion.Angle(agent.transform.rotation,desired)>.5f;j++){
                        agent.transform.rotation=Quaternion.RotateTowards(agent.transform.rotation,desired,3f);
                        yield return null;
                    }
                    float error=Quaternion.Angle(agent.transform.rotation,desired);
                    if(error>.5f){recorder.Error=new ExecutionError("Target bearing unavailable");yield break;}
                    Audit("drive-complete\t"+spec+"\t"+error);
                } finally {agent.updateRotation=turning;}
            } else if(f[1]=="pull"){
                var cols=target.GetComponentsInChildren<Collider>();
                var start=target.position;
                bool clear=false;
                foreach(var c in cols){
                    if(!c.enabled || c.isTrigger)continue;
                    clear=true;
                    var size=c.bounds.extents;
                    if(size.y<.01f)continue;
                    foreach(var hit in Physics.BoxCastAll(c.bounds.center,size-Vector3.up*.003f,axis,
                            Quaternion.identity,.04f,~0,QueryTriggerInteraction.Ignore)){
                        if(hit.transform==target || hit.transform.IsChildOf(target))continue;
                        Audit("pull-blocked\t"+Clean(hit.transform.name));
                        recorder.Error=new ExecutionError("Chair pull obstructed");yield break;
                    }
                }
                if(!clear){recorder.Error=new ExecutionError("Missing pull geometry");yield break;}
                for(int j=1;j<=20;j++){
                    target.position=start+axis*(.002f*j);Physics.SyncTransforms();yield return null;
                }
                float moved=Vector3.Distance(start,target.position);
                if(Mathf.Abs(moved-.04f)>.001f){recorder.Error=new ExecutionError("Pull failed");yield break;}
                Audit("drive-complete\t"+spec+"\t"+moved);
            } else if(f[1]=="plug"){
                // Socket and plug are isolated components of the reconstruction.
                var anchor=target.position+axis*.05f;
                var socket=new GameObject("CalibratedSocket").AddComponent<BoxCollider>();
                socket.transform.position=anchor;socket.size=Vector3.one*.008f;socket.isTrigger=true;
                var tip=new GameObject("CalibratedTip").AddComponent<SphereCollider>();
                tip.radius=.002f;tip.isTrigger=true;
                bool connected=false;bool failed=false;
                for(int j=0;j<=20;j++){
                    tip.transform.position=anchor+axis*((20-j)*.001f);
                    Physics.SyncTransforms();
                    bool contact=socket.bounds.Contains(tip.transform.position);
                    if((j==0 && contact) || (connected && !contact))failed=true;
                    connected=contact;yield return null;
                }
                UnityEngine.Object.Destroy(tip.gameObject);UnityEngine.Object.Destroy(socket.gameObject);
                if(failed || !connected){recorder.Error=new ExecutionError("Plug failed");yield break;}
                Audit("drive-complete\t"+spec+"\tengaged");
            } else {recorder.Error=new ExecutionError("Unknown actuator");yield break;}
        }
    }
    // A planning clearance only. Certification still uses the animated skin.
    static readonly bool Adaptive=Environment.GetEnvironmentVariable("VH_ADAPTIVE")=="1";
    // Rank native stance candidates by predicted carried-object clearance.
    // The audit still checks the achieved grasp and complete measured trace.
    static bool WristRoom(Vector3 point,Vector3 target,int line){
        if(Environment.GetEnvironmentVariable("VH_WRIST")!="1")return true;
        for(int i=line+1;i<commands.Length;i++){
            var fields=commands[i].Split('\t');
            if(fields[0]=="CLOSE")break;
            if(fields[0]!="GRAB" || fields.Length<2)continue;
            int id;
            if(!int.TryParse(fields[1],out id))break;
            var obj=Instance(id);
            if(!obj)break;
            var direction=target-point;direction.y=0f;
            if(direction.sqrMagnitude<.001f)break;
            direction.Normalize();
            float radius=.06f;
            foreach(var c in obj.GetComponentsInChildren<Collider>()){
                if(c.enabled && !c.isTrigger)
                    radius=Mathf.Max(radius,Mathf.Max(c.bounds.extents.x,c.bounds.extents.z));
            }
            var wrist=point+Vector3.up*.94f+direction*.10f;
            var lateral=Vector3.Cross(Vector3.up,direction)*.56f;
            bool clear=true;
            foreach(float sign in new[]{-1f,1f}){
                var tip=wrist+lateral*sign;
                foreach(var c in Physics.OverlapCapsule(tip,tip+direction*.12f,radius+.005f,~0,QueryTriggerInteraction.Ignore)){
                    if(c.transform.IsChildOf(obj))continue;
                    if(c.GetComponentInParent<Animator>())continue;
                    clear=false;
                }
            }
            Audit("wrist-candidate\t"+line+"\t"+id+"\t"+Vec27(point)+"\t"+radius+"\t"+clear);
            return clear;
        }
        return true;
    }
    static IEnumerator StandOff(int line){
        if(!Adaptive || commands==null || line<0 || line>=commands.Length)yield break;
        var cmd=commands[line].Split('\t');
        int id;
        if(cmd.Length<2 || (cmd[0]!="OPEN" && cmd[0]!="CLOSE") || !int.TryParse(cmd[1],out id))yield break;
        var target=Instance(id);
        var nav=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!target || !nav || !nav.isOnNavMesh)yield break;
        var animator=nav.GetComponentInChildren<Animator>();
        if(!animator || !animator.isHuman)yield break;
        var hip=animator.GetBoneTransform(HumanBodyBones.Hips);
        if(!hip)yield break;
        float best=10f, goal=0f;
        Vector3 normal=Vector3.zero;
        foreach(var c in target.GetComponentsInChildren<BoxCollider>()){
            if(!c.enabled || c.isTrigger)continue;
            var part=c.transform.parent;
            if(!part)continue;
            var name=part.name;
            bool fridge=name.Contains("Fridge_door_01");
            bool washer=name.Contains("Dishwasher_door");
            if(!washer && !fridge && !name.Contains("Kitchen_cabinet_door"))continue;
            var b=c.bounds;
            if(b.size.y<.45f || Mathf.Max(b.size.x,b.size.z)<.45f)continue;
            var delta=hip.position-b.ClosestPoint(hip.position);delta.y=0f;
            if(delta.magnitude>=best || delta.magnitude<.001f)continue;
            best=delta.magnitude;normal=delta.normalized;
            goal=fridge?.90f:washer?1.00f:.80f;
        }
        if(cmd[0]=="CLOSE"){
            // Infer the outward direction from the open panel and the fixed base.
            if(!target.name.Contains("Dishwasher"))yield break;
            Bounds panel=new Bounds(),foot=new Bounds();
            foreach(var box in target.GetComponentsInChildren<BoxCollider>()){
                if(!box.enabled || box.isTrigger || !box.transform.parent)continue;
                var b=box.bounds;
                if(Mathf.Min(b.size.x,b.size.z)<.45f)continue;
                // The door stops on an incline, so its vertical AABB can be tall.
                if(box.transform.parent.name.Contains("Dishwasher_door"))panel=b;
                else if(b.size.y<=.2f && (foot.size.y==0 || b.center.y<foot.center.y))foot=b;
            }
            if(panel.size.y==0 || foot.size.y==0)yield break;
            var offset=panel.center-foot.center;offset.y=0f;
            if(offset.magnitude<.35f)yield break;
            normal=Mathf.Abs(offset.x)>Mathf.Abs(offset.z)?
                Vector3.right*Mathf.Sign(offset.x):Vector3.forward*Mathf.Sign(offset.z);
            best=Vector3.Dot(hip.position-foot.center,normal)-
                 Vector3.Dot(foot.extents,new Vector3(Mathf.Abs(normal.x),0,Mathf.Abs(normal.z)));
            if(best<0f)yield break;
            goal=1f;
        }
        if(goal==0f)yield break;
        var start=hip.position;
        Audit("preflight\t"+line+"\t"+best+"\t"+goal+"\t"+nav.updatePosition);
        if(best>=goal || !nav.updatePosition || nav.pathPending)yield break;
        // A stopped NavMeshAgent may still report its completed path.
        if(nav.hasPath && !nav.isStopped && nav.velocity.sqrMagnitude>.0001f)yield break;
        bool wrist=cmd[0]=="OPEN" && target.name.Contains("Dishwasher") &&
            Environment.GetEnvironmentVariable("VH_WRIST")=="1";
        foreach(float side in wrist ? new[]{0f,-.08f,.08f,-.16f,.16f,-.24f,.24f} : new[]{0f,.12f,-.12f}){
            bool compact=cmd[0]=="OPEN" && target.name.Contains("Dishwasher") &&
                Environment.GetEnvironmentVariable("VH_WRIST")=="10";
            var end=nav.nextPosition+normal*Mathf.Min(compact ? .245f : .34f,goal-best)+Vector3.Cross(normal,Vector3.up)*side;
            NavMeshHit hit;
            if(!NavMesh.SamplePosition(end,out hit,.14f,nav.areaMask) ||
               Vector3.Dot(hit.position-nav.nextPosition,normal)<.025f)continue;
            if(wrist && !WristRoom(hit.position,target.position,line))continue;
            if(!Visible(target,hit.position+Vector3.up*1.1f,-1) &&
               !Visible(target,hit.position+Vector3.up*.85f,-1) &&
               !Visible(target,hit.position+Vector3.up*1.35f,-1))continue;
            var route=new NavMeshPath();
            if(!nav.CalculatePath(hit.position,route)||route.status!=NavMeshPathStatus.PathComplete ||
               route.corners.Length!=2)continue;
            if(nav.hasPath)nav.ResetPath();
            var stopped=nav.isStopped;var turn=nav.updateRotation;var stop=nav.stoppingDistance;
            try{
                nav.stoppingDistance=.005f;nav.updateRotation=false;
                if(!nav.SetPath(route))continue;
                nav.isStopped=false;
                for(int t=0;t<90 && nav.isOnNavMesh && nav.hasPath;t++){
                    if(!nav.pathPending && nav.remainingDistance<.015f)break;
                    yield return null;
                }
            }finally{
                if(nav && nav.isOnNavMesh){nav.ResetPath();nav.updateRotation=turn;nav.isStopped=stopped;nav.stoppingDistance=stop;}
            }
            Physics.SyncTransforms();
            if(compact && line+1<commands.Length && commands[line+1].StartsWith("PUTBACK\t")){
                int payload;
                if(int.TryParse(commands[line+1].Split('\t')[1],out payload)){
                    var carried=Instance(payload);
                    if(carried && LiveTool.Held(carried))
                        Audit("carry-stance\t"+line+"\t"+payload+"\t"+id+"\t"+Vec27(start)+"\t"+Vec27(hip.position));
                }
            }
            Audit("stand-off\t"+line+"\t"+Vector3.Dot(hip.position-start,normal)+"\t"+Vec27(hip.position));
            yield break;
        }
    }
    // A lateral stance can snap back to the same navmesh edge. Try an
    // oblique reach while the avatar is stopped, before native pickup.
    // A separate replay for an obstructed pickup. Move the agent along a
    // short native path and leave the article and all scene poses untouched.
    static IEnumerator ClearanceApproach(int line){
        string mode=Environment.GetEnvironmentVariable("VH_WRIST");
        if((mode!="3" && mode!="4") || commands==null || line<0 ||
           line>=commands.Length || !commands[line].StartsWith("GRAB\t"))yield break;
        int id;
        if(!int.TryParse(commands[line].Split('\t')[1],out id))yield break;
        var item=Instance(id);
        var nav=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!item || !nav || !nav.isOnNavMesh)yield break;
        Audit("clearance-start\t"+line+"\t"+id+"\t"+nav.updatePosition+"\t"+nav.pathPending+"\t"+nav.velocity.magnitude+"\t"+Vec27(nav.nextPosition)+"\t"+Vec27(item.position));
        if(!nav.updatePosition || nav.pathPending ||
           nav.velocity.sqrMagnitude>.001f || (item.position-nav.nextPosition).magnitude>2f)yield break;
        var from=nav.nextPosition;
        var dir=item.position-from;dir.y=0f;
        if(dir.sqrMagnitude<.01f)yield break;
        var lateral=Vector3.Cross(Vector3.up,dir.normalized)*(mode=="3"?1f:-1f);
        foreach(float step in new[]{.08f,.055f,.12f,.035f}){
            var goal=from+lateral*step-dir.normalized*.025f;
            NavMeshHit hit;
            if(!NavMesh.SamplePosition(goal,out hit,.035f,nav.areaMask) ||
               Vector3.Dot(hit.position-from,lateral)<.025f ||
               !(Visible(item,hit.position+Vector3.up*1.1f,-1) ||
                 Visible(item,hit.position+Vector3.up*1.35f,-1) ||
                 Visible(item,hit.position+Vector3.up*.85f,-1)))continue;
            var path=new NavMeshPath();
            if(!nav.CalculatePath(hit.position,path) || path.status!=NavMeshPathStatus.PathComplete ||
               path.corners.Length!=2)continue;
            var stopped=nav.isStopped;var turn=nav.updateRotation;var stop=nav.stoppingDistance;
            try{
                nav.updateRotation=false;nav.stoppingDistance=.003f;
                if(!nav.SetPath(path))continue;
                nav.isStopped=false;
                for(int t=0;t<60 && nav.isOnNavMesh && nav.hasPath;t++){
                    if(!nav.pathPending && nav.remainingDistance<.008f)break;
                    yield return null;
                }
            }finally{
                if(nav && nav.isOnNavMesh){nav.ResetPath();nav.updateRotation=turn;nav.isStopped=stopped;nav.stoppingDistance=stop;}
            }
            Physics.SyncTransforms();
            if(nav && nav.isOnNavMesh && Vector3.Distance(nav.nextPosition,hit.position)<.02f &&
               Vector3.Dot(nav.nextPosition-from,lateral)>.02f && CheckSight(line))
                Audit("clearance-step\t"+line+"\t"+id+"\t"+mode+"\t"+Vec27(from)+"\t"+Vec27(nav.nextPosition));
            yield break;
        }
    }
    static IEnumerator ObliqueReach(int line){
        var wristMode=Environment.GetEnvironmentVariable("VH_WRIST");
        if((wristMode!="2" && wristMode!="5" && wristMode!="6") || commands==null ||
           line<0 || line>=commands.Length || !commands[line].StartsWith("GRAB\t"))yield break;
        int id;
        if(!int.TryParse(commands[line].Split('\t')[1],out id))yield break;
        var item=Instance(id);
        var nav=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!item || !nav || !nav.isOnNavMesh || nav.pathPending || nav.velocity.sqrMagnitude>.001f)yield break;
        var facing=item.position-nav.transform.position;
        facing.y=0f;
        if(facing.sqrMagnitude<.01f || facing.magnitude>2f)yield break;
        float radius=.06f;
        foreach(var c in item.GetComponentsInChildren<Collider>()){
            if(c.enabled && !c.isTrigger)
                radius=Mathf.Max(radius,Mathf.Max(c.bounds.extents.x,c.bounds.extents.z));
        }
        var turns=wristMode=="5"?new[]{-8f,-12f,-16f,-24f}:wristMode=="6"?new[]{8f,12f,16f,24f}:new[]{0f,-20f,20f,-30f,30f,-40f,40f};
        foreach(float yaw in turns){
            var q=Quaternion.AngleAxis(yaw,Vector3.up)*Quaternion.LookRotation(facing);
            var tip=nav.nextPosition+q*new Vector3(.56f,.90f,.1f);
            var origin=nav.nextPosition+q*new Vector3(.17f,1.05f,.1f);
            bool clear=true;
            foreach(var c in Physics.OverlapCapsule(origin,tip,radius+.005f,~0,QueryTriggerInteraction.Ignore)){
                if(c.transform.IsChildOf(item) || c.transform.IsChildOf(nav.transform))continue;
                clear=false;break;
            }
            Audit("reach-candidate\t"+line+"\t"+id+"\t"+yaw+"\t"+clear);
            if(!clear)continue;
            if(yaw==0f)yield break;
            bool turn=nav.updateRotation;
            try{
                nav.updateRotation=false;
                for(int t=0;t<45 && Quaternion.Angle(nav.transform.rotation,q)>.1f;t++){
                    nav.transform.rotation=Quaternion.RotateTowards(nav.transform.rotation,q,2f);
                    yield return new WaitForFixedUpdate();
                }
            }finally{nav.updateRotation=turn;}
            Physics.SyncTransforms();
            if(wristMode!="2" && Quaternion.Angle(nav.transform.rotation,q)>.1f)yield break;
            Audit("reach-result\t"+line+"\t"+id+"\t"+Vec27(tip)+"\t"+Quat27(nav.transform.rotation));
            yield break;
        }
    }
    // Reorient the stationary avatar carrying the original object. A WALK
    // can share the PUTBACK index, so change stance only at the put action.
    static IEnumerator CarryTurn(IEnumerator action,int line){
        string mode=Environment.GetEnvironmentVariable("VH_WRIST");
        if((mode!="7" && mode!="8" && mode!="9" && mode!="11") || commands==null || line<0 || line>=commands.Length)yield break;
        var cmd=commands[line].Split('\t');
        if(cmd[0]!="PUTBACK" && cmd[0]!="PUTIN")yield break;
        int id;
        if(!int.TryParse(cmd[1],out id))yield break;
        var item=Instance(id);
        var nav=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        var label=action.GetType().Name;
        Audit("carry-window\t"+line+"\t"+id+"\t"+label);
        if(!label.Contains("Put") || !item || !LiveTool.Held(item) || !nav ||
           !nav.isOnNavMesh || nav.pathPending || nav.velocity.sqrMagnitude>.001f)yield break;
        var initial=item.position;
        var rotation=nav.transform.rotation;
        var target=Quaternion.AngleAxis(mode=="11"?20f:mode=="7"?10f:mode=="9"?-20f:-10f,Vector3.up)*rotation;
        var restore=nav.updateRotation;
        try{
            nav.updateRotation=false;
            for(int t=0;t<26 && Quaternion.Angle(nav.transform.rotation,target)>.05f;t++){
                nav.transform.rotation=Quaternion.RotateTowards(nav.transform.rotation,target,1f);
                yield return new WaitForFixedUpdate();
            }
        }finally{nav.updateRotation=restore;}
        Physics.SyncTransforms();
        if(LiveTool.Held(item) && Quaternion.Angle(nav.transform.rotation,target)<.1f &&
           Vector3.Distance(item.position,initial)>.01f)
            Audit("carry-turn\t"+line+"\t"+id+"\t"+mode+"\t"+Vec27(initial)+"\t"+Vec27(item.position));
    }
    static IEnumerator Boundary(IEnumerator action,int line,Recorder recorder){
        if(Planner && line>=0 && commands!=null && line<commands.Length &&
           commands[line].StartsWith("GRAB\t") && !CheckSight(line)){
            int id;
            if(int.TryParse(commands[line].Split('\t')[1],out id) && deferred.Contains(id))
                yield return RouteToVisible(id);
        }
        if(line>=0 && commands!=null && line<commands.Length &&
           commands[line].StartsWith("GRAB\t") && !CheckSight(line)){
            recorder.Error=new ExecutionError("No line of sight after opening");
            yield break;
        }
        if(RetryView)Audit("view-retry\t"+line);
        if(Adaptive)yield return StandOff(line);
        yield return ClearanceApproach(line);
        if(Array.IndexOf(new[]{"2","5","6"},Environment.GetEnvironmentVariable("VH_WRIST"))>=0)yield return ObliqueReach(line);
        yield return CarryTurn(action,line);
        yield return action;
        if(!recorder.BreakExecution() && Environment.GetEnvironmentVariable("VH_FIT")=="1"
           && line>=0 && commands!=null && line<commands.Length
           && commands[line].StartsWith("CLOSE\t") && currentLine==line){
            // Unity can finish its callback before the door reaches its stop.
            Audit("watch-endpoint\t"+line+"\t"+Time.frameCount);
            for(int t=0;t<40;t++)yield return null;
        }
        if(Receivers && readingBook>=0 && commands!=null && line>=0 && line<commands.Length &&
           commands[line].StartsWith("PUTOBJBACK\t"+readingBook+"\t") && !RestoreBookPose()){
            recorder.Error=new ExecutionError("Book did not return to reading slot");yield break;
        }
        if(Receivers && marker>=0 && commands!=null && line>=0 && line<commands.Length &&
           commands[line].StartsWith("PUTBACK\t"+marker+"\t")){
            for(int settle=0;settle<10;settle++)yield return new WaitForFixedUpdate();
            for(int t=0;t<3;t++){
                yield return new WaitForFixedUpdate();
                if(!ReleasedSheet()){recorder.Error=new ExecutionError("Unverified bookmark support");yield break;}
            }
        }
        if(!recorder.BreakExecution() && Mounted)yield return Actuate(line,recorder);
        if(recorder.BreakExecution())yield break;
        if(!active || active.writer==null || recorder.BreakExecution())yield break;
        FinishShelfGrab(line);
        if(deferred.Count>0 && Environment.GetEnvironmentVariable("VH_REAPPROACH")=="1")
            yield return Reapproach(line);
        if(Controller && deferred.Count>0 && line>=0 && commands!=null &&
           line<commands.Length && !commands[line].StartsWith("GRAB\t") && !CheckSight(line)){
            int id;
            if(int.TryParse(commands[line].Split('\t')[1],out id) && deferred.Contains(id))
                yield return RouteToVisible(id);
        }
        float speed=Time.timeScale;
        int before=active.tick;
        try{
            Time.timeScale=0f;
            Physics.SyncTransforms();
            active.Snapshot("hold");
            yield return null;
            if(active.tick!=before) {
                recorder.Error=new ExecutionError("Physics advanced during hold");
                yield break;
            }
            if(deferred.Count>0 && (commands==null || line>=commands.Length || (!commands[line].StartsWith("GRAB\t") && !CheckSight(line)))){
                recorder.Error=new ExecutionError("Post-action visibility unavailable");
                yield break;
            }
            Audit("resume\t"+line+"\t"+before);
        }finally{Time.timeScale=speed;}
    }
}
