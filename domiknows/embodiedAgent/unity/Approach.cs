using UnityEngine;
using UnityEngine.AI;

// Search on a disposable replay, without teleporting the avatar or the target.
public static class Approach {
    public static bool TryPath(NavMeshAgent agent, Collider handle, float reach,
                               float shoulderHeight, out NavMeshPath best) {
        best=null;
        if(!agent || !agent.isOnNavMesh || !handle || !handle.enabled ||
           !(reach>0) || float.IsInfinity(reach) || !(shoulderHeight>0) ||
           float.IsInfinity(shoulderHeight)) return false;
        float cost=float.PositiveInfinity;
        var target=handle.bounds.center;
        for(int i=0;i<16;++i) {
            var dir=Quaternion.Euler(0,22.5f*i,0)*Vector3.forward;
            foreach(float fraction in new[]{.55f,.75f,.95f}) {
                var point=target+dir*reach*fraction;
                point.y=agent.nextPosition.y;
                NavMeshHit hit;
                if(!NavMesh.SamplePosition(point,out hit,.2f,agent.areaMask)) continue;
                var start=hit.position+Vector3.up*shoulderHeight;
                var delta=target-start;
                RaycastHit contact;
                if(delta.sqrMagnitude==0 || !Physics.Raycast(start,delta.normalized,out contact,
                    reach,~0,QueryTriggerInteraction.Ignore) || contact.collider!=handle) continue;
                var path=new NavMeshPath();
                if(!agent.CalculatePath(hit.position,path) || path.status!=NavMeshPathStatus.PathComplete) continue;
                var corners=path.corners;
                if(corners.Length==0 || Vector3.Distance(corners[corners.Length-1],hit.position)>.05f) continue;
                float length=0;
                for(int j=1;j<corners.Length;j++) length+=Vector3.Distance(corners[j-1],corners[j]);
                if(length<cost) { best=path; cost=length; }
            }
        }
        return best!=null;
    }
}
