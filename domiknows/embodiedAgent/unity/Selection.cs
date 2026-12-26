// Additional approaches for targets with no authored interaction positions.
using System;
using System.Collections.Generic;
using System.Linq;
using System.IO;
using UnityEngine;
using UnityEngine.AI;

public sealed partial class Observer {
    static bool Receivers {get{return Interactions && Environment.GetEnvironmentVariable("VH_RECEIVERS")=="1";}}
    static readonly HashSet<int> described=new HashSet<int>();
    static string receiverRequest;
    static string[] marks=new string[0];
    static void InspectReceiver(GameObject obj){
        if(!Receivers || !obj)return;
        var steps=Plan();
        if(steps.Length==0)return;
        if(receiverRequest!=steps[0]){
            receiverRequest=steps[0];
            described.Clear();
            marker=readingBook=-1;
            restDesk=null;
            marks=File.Exists(path+".bookmarks")?File.ReadAllLines(path+".bookmarks"):new string[0];
        }
        if(!described.Add(obj.GetInstanceID()))return;
        var node=Identify(obj.transform);
        if(node==null || node.transform!=obj.transform)return;
        if(marks.Length>0){
            if(node.class_name=="novel" && marks.Any(k=>steps.Any(s=>s.StartsWith("PUTBACK\t"+k+"\t"))))
                FlatReadingSlot(obj,node.id);
            if(node.class_name=="notes" && marks.Contains(node.id.ToString())){
                // A loose bookmark fixture, scaled uniformly in the plane of the sheet.
                var sheet=obj.GetComponent<BoxCollider>();
                if(sheet && sheet.bounds.size.y<.01f && sheet.bounds.size.x>.15f && sheet.bounds.size.z>.15f){
                    var center=sheet.bounds.center;
                    var scale=obj.transform.localScale;
                    obj.transform.localScale=Vector3.Scale(scale,new Vector3(.35f,1,.35f));
                    Physics.SyncTransforms();
                    obj.transform.position+=center-sheet.bounds.center;
                    Physics.SyncTransforms();
                    Audit("bookmark-size\t"+node.id+"\t"+Vec27(sheet.bounds.size));
                }
            }
        }
        if(!new[]{"nightstand","desk","paper","pillow","novel","napkin","saucepan","coffemaker"}.Contains(node.class_name))return;
        foreach(var part in obj.GetComponentsInChildren<Transform>(true)){
            var renderer=part.GetComponent<Renderer>();
            var collider=part.GetComponent<Collider>();
            Audit("receiver-part\t"+node.id+"\t"+part.name+"\t"+part.gameObject.activeInHierarchy+"\t"+
                (renderer?Vec27(renderer.bounds.center)+Vec27(renderer.bounds.size):"-")+"\t"+
                (collider?Vec27(collider.bounds.center)+Vec27(collider.bounds.size):"-"));
        }
    }

    static int readingBook=-1,marker=-1;
    static Quaternion restRotation;
    static Vector3 restPosition;
    static Collider restDesk;
    // PUTOBJBACK restores the pivot but replaces rotation with the carry yaw.
    // Restore the reset orientation only at the verified original support.
    static bool RestoreBookPose(){
        var book=Instance(readingBook);
        if(!book || LiveTool.Held(book) || !restDesk || Vector3.Distance(book.position,restPosition)>.002f)return false;
        var box=book.GetComponent<Collider>();
        if(!box || !box.enabled)return false;
        var prior=book.rotation;
        book.rotation=restRotation;
        Physics.SyncTransforms();
        var b=box.bounds;
        if(Supported(b,restDesk) && !Physics.OverlapBox(b.center,b.extents,Quaternion.identity,~0,
            QueryTriggerInteraction.Ignore).Any(x=>x!=box)){
            Audit("book-rest\t"+readingBook+"\t"+Vec27(b.center)+"\t"+Vec27(b.size));
            return true;
        }
        book.rotation=prior;Physics.SyncTransforms();
        return false;
    }
    static bool Supported(Bounds sheet,Collider book){
        if(!book || !book.enabled)return false;
        foreach(float x in new[]{-1f,1f})foreach(float z in new[]{-1f,1f}){
            var p=sheet.center+new Vector3(x*sheet.extents.x,.02f-sheet.extents.y,z*sheet.extents.z);
            RaycastHit hit;
            if(!book.Raycast(new Ray(p,Vector3.down),out hit,.04f) ||
               hit.normal.y<.99f || Mathf.Abs(hit.point.y-sheet.min.y)>.003f)return false;
        }
        return true;
    }
    public static List<Vector3> SheetPosition(List<Vector3> points,Vector3 stance,GameObject item,
            GameObject receiver,bool inside,bool ignore){
        if(!Receivers || inside || ignore || points.Count!=0 || !item || !receiver ||
           readingBook<0 || Instance(readingBook)!=receiver.transform)return points;
        var node=Identify(item.transform);
        if(node==null || node.class_name!="notes" || !marks.Contains(node.id.ToString()))return points;
        var sheet=item.GetComponent<Collider>();
        var book=receiver.GetComponent<Collider>();
        if(!sheet || !book)return points;
        var goal=sheet.bounds;
        goal.center=book.bounds.center+Vector3.up*(book.bounds.extents.y+goal.extents.y+.001f);
        Audit("sheet-test\t"+Vec27(goal.center)+"\t"+Vec27(goal.size)+"\t"+Vec27(stance));
        var hand=stance+Vector3.up*1.1f;
        if(goal.size.y>.012f || !Supported(goal,book) || Vector3.Distance(goal.ClosestPoint(hand),hand)>1.3f ||
           Physics.OverlapBox(goal.center,goal.extents,Quaternion.identity,~0,QueryTriggerInteraction.Ignore)
           .Any(c=>!HeldQuery.Owns(c,item.transform)))return points;
        marker=node.id;
        points.Add(item.transform.position+goal.center-sheet.bounds.center);
        Audit("sheet-position\t"+marker+"\t"+readingBook);
        return points;
    }
    static bool ReleasedSheet(){
        var sheet=Instance(marker);
        var book=Instance(readingBook);
        if(!sheet || !book)return false;
        Physics.SyncTransforms();
        foreach(var t in new[]{book,sheet}){
            var c=t.GetComponent<Collider>();
            Audit("sheet-end\t"+t.name+"\t"+LiveTool.Held(t)+"\t"+Vec27(t.position)+"\t"+
                (c?c.enabled+" "+Vec27(c.bounds.center)+Vec27(c.bounds.size):"missing"));
        }
        if(LiveTool.Held(sheet) || LiveTool.Held(book))return false;
        var box=sheet.GetComponent<Collider>();
        if(!box || !box.enabled || box.bounds.size.y>.012f || !Supported(box.bounds,book.GetComponent<Collider>()))return false;
        Audit("sheet-released\t"+marker+"\t"+readingBook+"\t"+Vec27(box.bounds.center));
        return true;
    }

    // A book that will receive a loose sheet must rest on its broad face.
    // Rotate only at scene setup and keep the original supporting desk.
    static void FlatReadingSlot(GameObject book,int id){
        var plan=Plan();
        if(!plan.Any(s=>s.StartsWith("GRAB\t"+id+"\t")) ||
           !plan.Any(s=>s.StartsWith("PUTBACK\t")))return;
        var box=book.GetComponent<Collider>();
        if(!box || !box.enabled)return;
        Bounds b=box.bounds;
        if(b.size.x>=b.size.y || b.size.z>=b.size.y)return;
        RaycastHit floor;
        if(!Physics.Raycast(b.center-Vector3.right*(b.extents.x+.01f),Vector3.down,out floor,b.extents.y+.03f))return;
        var desk=Identify(floor.collider.transform);
        Audit("reading-floor\t"+(desk==null?"-":desk.class_name)+"\t"+Vec27(floor.point));
        if(desk==null || desk.class_name!="desk" || Mathf.Abs(floor.point.y-b.min.y)>.01f)return;
        var prev=book.transform.rotation;
        var origin=book.transform.position;
        book.transform.rotation=Quaternion.AngleAxis(90,Vector3.forward)*prev;
        Physics.SyncTransforms();
        var extent=box.bounds.extents;
        var center=new Vector3(b.center.x,floor.point.y+extent.y+.001f,b.center.z);
        for(int i=0;i<17;i++)for(int j=0;j<31;j++){
            var c=center+new Vector3(.05f*(3-i),0,.05f*(j-15));
            // Reserve clearance for the loose sheet as well as the book.
            if(Physics.OverlapBox(c+Vector3.up*(extent.y+.01f),new Vector3(.07f,.009f,.07f),
                Quaternion.identity,~0,QueryTriggerInteraction.Ignore).Any(x=>x!=box))continue;
            if(Physics.OverlapBox(c,extent,Quaternion.identity,~0,QueryTriggerInteraction.Ignore).Any(x=>x!=box))continue;
            int supported=0;
            foreach(float x in new[]{-1f,1f})foreach(float z in new[]{-1f,1f}){
                RaycastHit hit;
                if(floor.collider.Raycast(new Ray(c+new Vector3(x*extent.x,0,z*extent.z),Vector3.down),out hit,extent.y+.003f)
                    && Mathf.Abs(hit.point.y-floor.point.y)<.002f)supported++;
            }
            if(supported!=4)continue;
            book.transform.position+=c-box.bounds.center;
            Physics.SyncTransforms();
            readingBook=id;
            restDesk=floor.collider;
            restRotation=book.transform.rotation;
            restPosition=book.transform.position;
            Audit("reading-slot\t"+id+"\t"+desk.id+"\t"+Vec27(b.center)+"\t"+Vec27(box.bounds.center)+"\t"+Vec27(box.bounds.size));
            return;
        }
        Audit("reading-blocked\t"+Vec27(extent));
        book.transform.rotation=prev;book.transform.position=origin;Physics.SyncTransforms();
    }
    static bool Interactions {get{return SelectionRecovery && Environment.GetEnvironmentVariable("VH_INTERACTIONS")=="1";}}

    // ProcessPutBack marks the item ungrabbed but unlike ProcessPutAction
    // leaves the hand occupied in the successor. Never mutate the parent.
    public static void RestoreHand(object next,GameObject released){
        if(!SelectionRecovery || !released)return;
        const string right="RIGHT_HAND_OBJECT",left="LEFT_HAND_OBJECT";
        // State is internal to the player. Resolve only the two known overloads.
        const System.Reflection.BindingFlags flags=System.Reflection.BindingFlags.Instance |
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
        var get=next.GetType().GetMethod("GetGameObject",flags,null,new[]{typeof(string)},null);
        var remove=next.GetType().GetMethod("RemoveObject",flags,null,new[]{typeof(string)},null);
        if(get==null || remove==null)return;
        bool r=get.Invoke(next,new object[]{right}) as GameObject==released;
        bool l=get.Invoke(next,new object[]{left}) as GameObject==released;
        if(r==l)return;
        remove.Invoke(next,new object[]{r?right:left});
        var node=Identify(released.transform);
        Audit("release-hand\t"+(node==null?-1:node.id)+"\t"+(r?right:left));
    }
    static int deepest=-1;
    static string planningToken;
    public static void TracePlanning(StoryGenerator.Utilities.IAction action){
        if(!SelectionRecovery || action==null)return;
        int line=action.ScriptLine;
        if(line<=0){
            var steps=Plan();
            if(steps.Length==0)return;
            string token=steps[0].Split('\t')[4];
            if(token!=planningToken){planningToken=token;deepest=-1;}
        }
        if(line<=deepest)return;
        deepest=line;
        Audit("planner-step\t"+line+"\t"+action.GetType().Name);
    }
    static bool SelectionRecovery {
        get { return Environment.GetEnvironmentVariable("VH_SELECTION")=="1"; }
    }
    static void FindApproaches(List<Vector3> points, GameObject target, NavMeshAgent agent){
        if(!SelectionRecovery || points.Count!=0 || !target)return;
        var node=Identify(target.transform);
        if(node==null || Instance(node.id)!=target.transform)return;
        Physics.SyncTransforms();
        bool basin=node.class_name=="sink";
        var center=target.transform.position;
        foreach(var c in target.GetComponentsInChildren<Collider>()){
            if(c.enabled && c.bounds.size.sqrMagnitude>0){center=c.bounds.center;break;}
        }
        Audit("search-origin\t"+node.id+"\t"+Vec27(center)+"\t"+Vec27(target.transform.position));
        int routes=0;
        for(int i=0;i<32 && points.Count<6;i++)foreach(float radius in new[]{.65f,.85f,.48f,1.05f}){
            var p=center+Quaternion.Euler(0,11.25f*i,0)*Vector3.forward*radius;
            p.y=agent.nextPosition.y;
            NavMeshHit hit;
            if(!NavMesh.SamplePosition(p,out hit,.18f,agent.areaMask))continue;
            var route=new NavMeshPath();
            if(!agent.CalculatePath(hit.position,route)||route.status!=NavMeshPathStatus.PathComplete)continue;
            routes++;
            bool clear=false;
            if(basin){
                // The authored basin is a horizontal placement plane. Check
                // access to the space immediately above it, including the rim.
                var radial=hit.position-center;radial.y=0;
                foreach(float h in new[]{1.35f,1.15f,1.5f}){
                    var arm=hit.position+Vector3.up*h;
                    var end=center+Vector3.up*.16f+radial.normalized*.14f;
                    if(Vector3.Distance(arm,end)>1.05f)continue;
                    if(Physics.CheckCapsule(arm,end,.008f,~0,QueryTriggerInteraction.Ignore))continue;
                    clear=true;break;
                }
            } else {
                clear=Visible(target.transform,hit.position+Vector3.up*1.25f,-1) ||
                      ShelfView(target.transform,hit.position,false);
            }
            if(!clear)continue;
            if(points.Exists(q=>Vector3.Distance(q,hit.position)<.12f))continue;
            points.Add(hit.position);
            Audit("reachable-target\t"+node.id+"\t"+Vec27(hit.position)+"\t"+Vec27(center)+"\t"+route.status);
            if(points.Count>=6)break;
        }
        if(node.class_name=="water")
            points.Sort((p,q)=>(p-center).sqrMagnitude.CompareTo((q-center).sqrMagnitude));
        Audit("search-result\t"+node.id+"\t"+routes+"\t"+points.Count);
    }
}
