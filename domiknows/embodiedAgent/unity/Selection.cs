// Additional approaches for targets with no authored interaction positions.
using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.AI;

public sealed partial class Observer {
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
