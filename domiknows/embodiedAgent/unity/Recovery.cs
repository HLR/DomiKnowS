using UnityEngine;
using UnityEngine.AI;
using StoryGenerator.Utilities;
using System.IO;
using System;

public sealed partial class Observer {
    static bool Recovery { get {return Environment.GetEnvironmentVariable("VH_RECOVER")=="1";} }
    static void Audit(string text) {
        if (Recovery) File.AppendAllText(path+".audit", text+"\n");
    }
    static readonly bool Refined=Environment.GetEnvironmentVariable("VH_REFINED")=="1";
    static string lastLayout;
    // Calibrated reset only. A free slot is still subject to the replay checks.
    static string slotRequest;
    static void FitContents(){
        if(Environment.GetEnvironmentVariable("VH_FIT")!="1" || !File.Exists(path+".slots"))return;
        var plan=Plan();
        if(plan.Length==0 || slotRequest==plan[0])return;
        var specs=File.ReadAllLines(path+".slots");
        foreach(var line in specs){
            var fields=line.Split(' ');
            if(!Instance(int.Parse(fields[1])) || !Instance(int.Parse(fields[2])))return;
        }
        slotRequest=plan[0];
        ArrangeGarments(specs);
        foreach(var line in specs){
            var fields=line.Split(' ');
            if(fields[0]=="textile")continue;
            var root=Instance(int.Parse(fields[1]));
            var item=Instance(int.Parse(fields[2]));
            var colliders=item.GetComponentsInChildren<Collider>();
            if(colliders.Length!=1 || !colliders[0].enabled || colliders[0].isTrigger)continue;
            var b=colliders[0].bounds;
            var pos=b.center;
            var bottle=fields[0]=="bottle";
            var shelf=fields[0]=="shelf" || bottle;
            var originalPosition=item.position;
            var originalRotation=item.rotation;
            var initial=b;
            bool rotated=false;
            bool supported=false;
            foreach(var box in root.GetComponentsInChildren<BoxCollider>()){
                if(!box.enabled || box.isTrigger || !box.transform.parent)continue;
                var floor=box.bounds;
                if(shelf){
                    if(floor.size.x<2f || floor.size.y>.04f ||
                       Mathf.Abs(floor.max.y-b.min.y)>.002f ||
                       b.center.x>floor.max.x-floor.size.x/4 ||
                       b.center.z<floor.min.z || b.center.z>floor.max.z || b.size.z>floor.size.z-.02f)continue;
                    // Door 01 opens the rightmost of four bays.
                    bool door=false;
                    foreach(var part in root.GetComponentsInChildren<BoxCollider>()){
                        if(part.transform.parent && part.transform.parent.name.Contains("Kitchen_cabinet_door_01")
                           && part.bounds.size.x>.55f && part.bounds.center.x>floor.max.x-floor.size.x/4)
                           door=true;
                    }
                    if(!door)continue;
                    float ceiling=float.PositiveInfinity;
                    foreach(var cap in root.GetComponentsInChildren<BoxCollider>()){
                        if(!cap.enabled || cap.isTrigger || cap.bounds.size.x<floor.size.x*.95f ||
                           cap.bounds.size.y>.04f || cap.bounds.min.y<=floor.max.y)continue;
                        ceiling=Mathf.Min(ceiling,cap.bounds.min.y);
                    }
                    if(bottle && !rotated && b.max.y+.003f>ceiling){
                        if(!item.name.Contains("Bottle_water") || b.size.x+.006f>ceiling-floor.max.y)continue;
                        item.rotation=Quaternion.AngleAxis(90f,Vector3.forward)*originalRotation;
                        Physics.SyncTransforms();
                        var size=colliders[0].bounds.size;
                        pos.y=floor.max.y+size.y*.5f;
                        b=new Bounds(pos,size);
                        rotated=true;
                    }
                    if(b.max.y+.003f>ceiling || b.size.z+.02f>floor.size.z)continue;
                    pos.z=floor.center.z;
                    foreach(float fraction in new[]{.75f,.26f}){
                        pos.x=floor.max.x-floor.size.x*.25f*fraction;
                        if(pos.x-b.extents.x<floor.max.x-floor.size.x*.25f+.02f ||
                           pos.x+b.extents.x>floor.max.x-.02f)continue;
                        if(FreeSlot(pos,b)){supported=true;break;}
                    }
                }else{
                    if(!box.transform.parent.name.Contains("Dishwasher_tray_01") ||
                       floor.size.y>.02f || Mathf.Min(floor.size.x,floor.size.z)<.7f ||
                       b.min.y<=floor.max.y+.1f || b.min.x<floor.min.x || b.max.x>floor.max.x ||
                       b.min.z<floor.min.z || b.max.z>floor.max.z)continue;
                    pos.y=floor.max.y+b.extents.y;
                    if(fields[0]=="rack"){
                        foreach(float z in new[]{.25f,.5f,.75f}){
                            foreach(float x in new[]{.23f,.5f,.77f}){
                                pos.x=floor.min.x+floor.size.x*x;
                                pos.z=floor.min.z+floor.size.z*z;
                                if(pos.x-b.extents.x<floor.min.x+.01f || pos.x+b.extents.x>floor.max.x-.01f ||
                                   pos.z-b.extents.z<floor.min.z+.01f || pos.z+b.extents.z>floor.max.z-.01f)continue;
                                if(FreeSlot(pos,b)){supported=true;break;}
                            }
                            if(supported)break;
                        }
                    }else supported=FreeSlot(pos,b);
                }
                if(supported)break;
            }
            if(!supported){
                if(rotated){item.rotation=originalRotation;Physics.SyncTransforms();}
                continue;
            }
            item.position+=pos-colliders[0].bounds.center;
            Physics.SyncTransforms();
            var actual=colliders[0].bounds;
            if(Vector3.Distance(actual.center,pos)>.001f || Vector3.Distance(actual.size,b.size)>.001f){
                item.position=originalPosition;item.rotation=originalRotation;Physics.SyncTransforms();
                continue;
            }
            if(rotated)Audit("shelf-rotation\t"+line+"\t"+Quat27(originalRotation)+"\t"+Quat27(item.rotation));
            Audit("fit-content\t"+line+"\t"+Vec27(initial.center)+"\t"+Vec27(colliders[0].bounds.center));
        }
    }
    static bool FreeSlot(Vector3 pos,Bounds b){
        if(b.extents.y<=.002f)return false;
        return !Physics.CheckBox(pos,b.extents+new Vector3(.003f,-.002f,.003f),
            Quaternion.identity,~0,QueryTriggerInteraction.Ignore);
    }
    static void Layout(){
        if(Environment.GetEnvironmentVariable("VH_FIXTURES")!="1" || !File.Exists(path+".layout"))return;
        var raw=File.ReadAllText(path+".layout");
        if(raw.Length==0 || raw==lastLayout)return;
        var parts=raw.Split(' ');
        var root=Instance(int.Parse(parts[1]));
        if(!root || !root.name.Contains("Dishwasher"))return;
        var offset=new Vector3(.05f,0,.2f);
        var q=Quaternion.Euler(0,180,0);
        if(Vector3.Distance(root.position,new Vector3(-2.625078f,0f,-5.499998f))>.02f ||
           Quaternion.Angle(root.rotation,Quaternion.identity)>1f){
            Audit("layout-skipped");lastLayout=raw;return;
        }
        var p=root.position;
        for(int i=2;i<parts.Length;i++){
           var child=Instance(int.Parse(parts[i]));
           if(!child){Audit("fixture-absent\t"+parts[i]);continue;}
           if(!child.IsChildOf(root)){
               child.position=p+offset+q*(child.position-p);
               child.rotation=q*child.rotation;
           }
        }
        root.position+=offset;
        root.rotation=q*root.rotation;
        Physics.SyncTransforms();
        Audit("fixture-placement\t"+p+"\t"+root.position+"\t"+root.rotation);
        lastLayout=raw;
    }
    static bool Mounted {get{return Environment.GetEnvironmentVariable("VH_MOUNTED")=="1";}}
    static string mountedRequest;
    static void MountFixtures(){
        if(!Mounted || !File.Exists(path+".mounts"))return;
        var plan=Plan();
        if(plan.Length==0 || mountedRequest==plan[0])return;
        var lines=File.ReadAllLines(path+".mounts");
        foreach(var line in lines){
            var fields=line.Split(' ');
            if(fields[0]=="textile")continue;
            var root=Instance(int.Parse(fields[0]));
            if(!root || root.name!=fields[1])return;
            var family=new System.Collections.Generic.List<Transform>();
            for(int i=3;i<fields.Length;i++){
                var child=Instance(int.Parse(fields[i]));
                if(!child)return;
                family.Add(child);
            }
            var delta=Vector3.forward*float.Parse(fields[2],System.Globalization.CultureInfo.InvariantCulture);
            foreach(var child in family)
                if(!child.IsChildOf(root) && !family.Exists(other=>other!=child && child.IsChildOf(other)))
                    child.position+=delta;
            root.position+=delta;
            Physics.SyncTransforms();
            Audit("mounted-fixture\t"+line+"\t"+Vec27(root.position));
        }
        mountedRequest=plan[0];
    }
    public static bool Candidate(IObjectSelector selector, GameObject obj) {
        if (obj && Environment.GetEnvironmentVariable("VH_CALIBRATED")=="1"
            && obj.name=="PRE_FUR_Kitchen_cabinets_01") {
            EnvironmentObject n;
            if(nodes.TryGetValue(obj.transform.GetInstanceID(),out n) && n.transform==obj.transform
                && n.id>=1000 && obj.GetComponent<MountHeight>()==null) {
                obj.AddComponent<MountHeight>();
                obj.transform.position+=Vector3.up*.014f;
                Physics.SyncTransforms();
                Audit("cabinet-mount\t"+n.id+"\t"+obj.name+"\t0.014");
            }
        }
        MountFixtures();
        Layout();
        FitContents();
        bool ok=selector.IsSelectable(obj);
        if(ok)InspectReceiver(obj);
        if(Recovery && obj){
            EnvironmentObject node;
            if(nodes.TryGetValue(obj.transform.GetInstanceID(),out node) && node.transform==obj.transform &&
                (ok || node.id>=1000))
                Audit("selection\t"+node.id+"\t"+Clean(node.class_name)+"\t"+Clean(obj.name)+"\t"+
                    obj.activeInHierarchy+"\t"+obj.GetComponentsInChildren<Collider>().Length+"\t"+ok);
        }
        return ok;
    }
    public static System.Collections.Generic.List<Vector3> ApproachPoints(
            System.Collections.Generic.List<Vector3> original, GameObject target) {
        if(!Recovery || !target || original==null) return original;
        Audit("positions\t"+Clean(target.name)+"\t"+original.Count);
        // Retain only native waypoints. Prefer reach positions with room for
        // the loaded arm between the article and the kitchen door.
        if(Refined && original.Count>1 && (target.name.Contains("Dish_plate") ||
           target.name.Contains("Cutlery") || target.name.Contains("Bowl"))){
            var door=Instance(222);
            if(door){
                var solids=door.GetComponentsInChildren<Collider>();
                var safe=new System.Collections.Generic.List<Vector3>();
                foreach(var point in original){
                    var hand=point+Vector3.up*.92f;
                    var aim=target.transform.position;
                    aim.y=hand.y;
                    bool clear=true;
                    foreach(var solid in solids){
                        if(!solid.enabled || solid.isTrigger)continue;
                        var bounds=solid.bounds;
                        bounds.Expand(.42f);
                        float dist;
                        if(bounds.Contains(hand) || (bounds.IntersectRay(new Ray(hand,aim-hand),out dist)
                            && dist<=Vector3.Distance(hand,aim)))clear=false;
                    }
                    if(clear)safe.Add(point);
                }
                Audit("grasp-options\t"+Clean(target.name)+"\t"+original.Count+"\t"+safe.Count);
                if(safe.Count>0)return safe;
            }
        }
        if(Mounted && original.Count>1 && target.name.Contains("Dishwasher")){
            var center=target.transform.position;
            original.Sort((a,b)=>Mathf.Abs(Vector3.Dot(b-center,target.transform.right)).CompareTo(
                                 Mathf.Abs(Vector3.Dot(a-center,target.transform.right))));
        }
        if(Planner && original.Count>0 && (target.name.Contains("Dishwasher") ||
           target.name.Contains("WashingMachine") || target.name.Contains("Fridge") ||
           target.name.Contains("Kitchen_cabinets"))){
            if((Controller && !(Refined && target.name.Contains("Fridge"))) ||
               Environment.GetEnvironmentVariable("VH_SIDE_APPROACH")=="1"){
                // Sample alternate floor positions. Native path planning, IK,
                // action completion and the skin-contact audit still apply.
                var offset=target.name.Contains("Fridge") ? Vector3.back*.19f :
                    target.name.Contains("Kitchen_cabinets") ? Vector3.forward*.05f :
                    Vector3.left*.21f;
                if(Controller){
                    var local=target.transform;
                    if(target.name.Contains("Fridge"))offset=-local.forward*.23f;
                    else if(target.name.Contains("Kitchen_cabinets"))offset=local.forward*.08f;
                    else{
                        var sign=Vector3.Dot(original[0]-local.position,local.right)<0?-1f:1f;
                        offset=local.right*sign*.24f;
                    }
                    offset.y=0f;
                }
                var alternatives=new System.Collections.Generic.List<Vector3>();
                foreach(var origin in original){
                    NavMeshHit hit;
                    var trial=origin+offset;
                    trial.y=target.transform.position.y;
                    if(!NavMesh.SamplePosition(trial,out hit,1f,NavMesh.AllAreas))continue;
                    trial.y=hit.position.y;
                    if(Vector3.Distance(trial,hit.position)>.04f)continue;
                    if(!Visible(target.transform,hit.position+Vector3.up*1.35f,-1))continue;
                    alternatives.Add(hit.position);
                    Audit("stance-candidate\t"+Clean(target.name)+"\t"+origin+"\t"+hit.position);
                }
                if(alternatives.Count>0)return alternatives;
            }
            var nav=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
            if(nav && nav.isOnNavMesh){
                var origin=original[0];
                var side=target.transform.right;
                if(Vector3.Dot(origin-target.transform.position,side)<0)side=-side;
                float offset=target.name.Contains("Kitchen_cabinets")?.04f:
                             target.name.Contains("Fridge")?.12f:.2f;
                foreach(var shift in new[]{side,-side,Vector3.forward,Vector3.back}){
                    NavMeshHit hit;
                    if(!NavMesh.SamplePosition(origin+shift*offset,out hit,.03f,nav.areaMask))continue;
                    var route=new NavMeshPath();
                    if(!nav.CalculatePath(hit.position,route)||route.status!=NavMeshPathStatus.PathComplete)continue;
                    if(!Visible(target.transform,hit.position+Vector3.up*1.35f,-1))continue;
                    original.Insert(0,hit.position);
                    Audit("stance-candidate\t"+Clean(target.name)+"\t"+hit.position);
                    break;
                }
            }
        }
        if(Interactions && original.Count>0 && target.name=="Sink"){
            var walker=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
            if(walker && walker.isOnNavMesh){
                var basinPoints=new System.Collections.Generic.List<Vector3>();
                FindApproaches(basinPoints,target,walker);
                basinPoints.Sort((a,b)=>(a-target.transform.position).sqrMagnitude.CompareTo((b-target.transform.position).sqrMagnitude));
                if(basinPoints.Count>0)original.Insert(0,basinPoints[0]);
            }
        }
        if(original.Count!=0) return original;
        if(Environment.GetEnvironmentVariable("VH_BASIN")=="1" && target.name=="Sink"){
        var navProbe=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(navProbe && navProbe.isOnNavMesh){
            var originProbe=target.transform.position;
            foreach(float reachProbe in new[]{.62f,.80f,.99f,1.15f}){
                for(int z=0;z<32;z++){
                    var pos=originProbe+Quaternion.Euler(0,z*11.25f,0)*Vector3.forward*reachProbe;
                    pos.y=navProbe.nextPosition.y;
                    NavMeshHit place;
                    if(!NavMesh.SamplePosition(pos,out place,.16f,navProbe.areaMask))continue;
                    var route=new NavMeshPath();
                    if(!navProbe.CalculatePath(place.position,route)||route.status!=NavMeshPathStatus.PathComplete)continue;
                    if(!Visible(target.transform,place.position+Vector3.up*1.35f,-1)) continue;
                    original.Add(place.position);
                    if(original.Count>=6)break;
                }
                if(original.Count>=6)break;
            }
        }
        Audit("basin-approach\t"+Clean(target.name)+"\t"+original.Count);
        if(original.Count>0)return original;
        }
        var agent=UnityEngine.Object.FindObjectOfType<NavMeshAgent>();
        if(!agent || !agent.isOnNavMesh) return original;
        foreach(var c in target.GetComponentsInChildren<Collider>()){
            if(!c.enabled || c.isTrigger) continue;
            for(int j=0;j<16;j++){
                Vector3 side=Quaternion.Euler(0,22.5f*j,0)*Vector3.forward;
                var point=c.bounds.ClosestPoint(c.bounds.center+side*2f)+side*.55f;
                point.y=agent.nextPosition.y;
                NavMeshHit hit;
                if(!NavMesh.SamplePosition(point,out hit,.2f,agent.areaMask)) continue;
                var pathCandidate=new NavMeshPath();
                if(!agent.CalculatePath(hit.position,pathCandidate) ||
                    pathCandidate.status!=NavMeshPathStatus.PathComplete) continue;
                var arm=hit.position+Vector3.up*1.25f;
                var delta=c.bounds.center-arm;
                RaycastHit contact;
                if(!Physics.Raycast(arm,delta.normalized,out contact,.95f,~0,
                    QueryTriggerInteraction.Ignore) || contact.collider!=c) continue;
                original.Add(hit.position);
                Audit("approach\t"+Clean(target.name)+"\t"+hit.position);
                return original;
            }
        }
        TryDeferred(original,target,agent);
        FindApproaches(original,target,agent);
        return original;
    }
    // Diagnostic-only fallback for an invalid authored appliance waypoint.
    // Never choose among multiple instances, and never move the appliance.
    static int currentLine = -1;
    static int ApplianceId() {
        var file=path+".appliances";
        if(!File.Exists(file) || currentLine<0) return -1;
        var ids=File.ReadAllLines(file);
        int id;
        return currentLine<ids.Length && int.TryParse(ids[currentLine],out id) ? id : -1;
    }
    static bool AppliancePath(NavMeshAgent agent,ref Vector3 goal,NavMeshPath result) {
        int requested=ApplianceId();
        if(requested<0) return false;
        Transform appliance=null;
        foreach(var n in nodes.Values) {
            if(n==null || n.id!=requested || !n.transform || !n.transform.gameObject.activeInHierarchy ||
               (n.class_name!="dishwasher" && !(requested==291 && n.class_name=="coffeepot" && Environment.GetEnvironmentVariable("VH_FIXTURES")=="1")) ||
               Vector3.Distance(n.transform.position,goal)>1.8f) continue;
            if(appliance && appliance!=n.transform) return false;
            appliance=n.transform;
        }
        if(!appliance) return false;
        int connected=0,visible=0;
        var colliders=appliance.GetComponentsInChildren<Collider>();
        foreach(var c in colliders) {
            if(!c.enabled || c.isTrigger) continue;
            Vector3 center=c.bounds.center;
            for(int j=0;j<24;j++) {
                var side=Quaternion.Euler(0,15*j,0)*Vector3.forward;
                var point=c.bounds.ClosestPoint(center+side*2f)+side*.5f;
                point.y=agent.nextPosition.y;
                NavMeshHit hit;
                if(!NavMesh.SamplePosition(point,out hit,.25f,agent.areaMask)) continue;
                var trial=new NavMeshPath();
                if(!agent.CalculatePath(hit.position,trial) || trial.status!=NavMeshPathStatus.PathComplete) continue;
                var corners=trial.corners;
                if(corners.Length==0 || Vector3.Distance(corners[corners.Length-1],hit.position)>.05f) continue;
                connected++;
                var shoulder=hit.position+Vector3.up*1.25f;
                var delta=center-shoulder;
                RaycastHit contact;
                if(!Physics.Raycast(shoulder,delta.normalized,out contact,.95f,~0,
                     QueryTriggerInteraction.Ignore) || contact.collider!=c) continue;
                visible++;
                if(!agent.CalculatePath(hit.position,result) || result.status!=NavMeshPathStatus.PathComplete) continue;
                Audit("appliance-path\t"+goal+"\t"+hit.position+"\t"+contact.distance);
                goal=hit.position;
                return true;
            }
        }
        Audit("appliance-blocked\t"+connected+"\t"+visible);
        return false;
    }
    // Called with a reference to the coroutine destination. SetDestination
    // and the subsequent arrival test must use the same validated approach.
    public static bool Route(NavMeshAgent agent,ref Vector3 goal,NavMeshPath pathOut) {
        bool ok=agent.CalculatePath(goal,pathOut);
        if(!Recovery) return ok;
        Audit("path\t"+agent.nextPosition+"\t"+goal+"\t"+agent.areaMask+"\t"+pathOut.status+"\t"+pathOut.corners.Length);
        if((ok && pathOut.status==NavMeshPathStatus.PathComplete) || !agent.isOnNavMesh) return ok;
        for(int r=1;r<=5;r++) for(int i=0;i<16;i++){
            Vector3 p=goal+Quaternion.Euler(0,22.5f*i,0)*Vector3.forward*(r*.1f);
            p.y=agent.nextPosition.y;
            NavMeshHit hit;
            if(!NavMesh.SamplePosition(p,out hit,.10f,agent.areaMask) ||
                Vector3.Distance(hit.position,new Vector3(goal.x,p.y,goal.z))>.51f || Mathf.Abs(hit.position.y-goal.y)>1.1f) continue;
            var trial=new NavMeshPath();
            if(!agent.CalculatePath(hit.position,trial) || trial.status!=NavMeshPathStatus.PathComplete) continue;
            var corners=trial.corners;
            if(corners.Length==0 || Vector3.Distance(corners[corners.Length-1],hit.position)>.05f) continue;
            if(!agent.CalculatePath(hit.position,pathOut) || pathOut.status!=NavMeshPathStatus.PathComplete) continue;
            Audit("alternate\t"+goal+"\t"+hit.position+"\t"+corners.Length);
            goal=hit.position;
            return true;
        }
        if(AppliancePath(agent,ref goal,pathOut)) return true;
        Audit("unreachable\t"+goal);
        return agent.CalculatePath(goal,pathOut);
    }
}

public sealed class MountHeight : MonoBehaviour {}
