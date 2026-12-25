// Additional calibrated depth sensors on the moving agent for shelving.
// No collision layer exclusions, displaced origins or target-only ray casts.
using System;
using UnityEngine;

public sealed partial class Observer {
    static bool ShelfSensors { get { return Environment.GetEnvironmentVariable("VH_SHELF_VIEW")=="1"; } }
    static void FinishShelfGrab(int line) {
        // Deferred selection compensates for the *closed* starting container.
        // After extraction, later grasps use the native selection at the new location.
        if(!ShelfSensors ||
           commands==null || line<0 || line>=commands.Length)return;
        var fields=commands[line].Split('\t');
        int id;
        if(fields.Length>1 && fields[0]=="GRAB" && int.TryParse(fields[1],out id)
           && deferred.Remove(id))Audit("shelf-extracted\t"+line+"\t"+id);
    }
    static bool ShelfView(Transform target, Vector3 position, bool record) {
        if(!ShelfSensors)return false;
        foreach(var c in target.GetComponentsInChildren<Collider>()){
            if(!c.enabled || c.isTrigger)continue;
            if(record)Audit("view-target\t"+c.name+"\t"+Vec27(c.bounds.center)+"\t"+Vec27(c.bounds.size)+"\t"+Vec27(position));
            foreach(float height in new[]{.95f,.8f,.65f,.5f,.35f,1.8f,1.95f,2.1f,2.25f}){
                if(Mathf.Abs(height+position.y-c.bounds.center.y)>c.bounds.extents.y+.65f)continue;
                Vector3 start=position+Vector3.up*height;
                if(Physics.CheckSphere(start,.01f,~0,QueryTriggerInteraction.Ignore))continue;
                foreach(var aim in SightTargets(c.bounds,start)){
                    Vector3 ray=aim-start;
                    if(ray.magnitude>1.3f || ray.magnitude<.001f)continue;
                    RaycastHit first;
                    if(!Physics.Raycast(start,ray.normalized,out first,ray.magnitude+.001f,~0,QueryTriggerInteraction.Ignore))continue;
                    if(record && aim==c.bounds.center)Audit("view-first\t"+height+"\t"+first.collider.name+"\t"+Vec27(first.point));
                    if(first.collider==c || first.collider.transform.IsChildOf(target)){
                        if(record)Audit("shelf-visible\t"+Vec27(start)+"\t"+Vec27(first.point)+"\t"+first.collider.name);
                        return true;
                    }
                }
            }
        }
        return false;
    }
}
