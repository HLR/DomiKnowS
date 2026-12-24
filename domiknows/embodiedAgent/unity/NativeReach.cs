// FinalIK in the 2018.3 Linux player lives in Assembly-CSharp-firstpass.
using System;
using UnityEngine;
using RootMotion.FinalIK;

public sealed class NativeReach {
    readonly FullBodyBipedIK ik;
    readonly IKEffector effector;
    readonly Vector3 start;
    readonly Quaternion initial;
    readonly float duration;
    readonly Transform goal;
    float elapsed;
    public NativeReach(FullBodyBipedIK solver, FullBodyBipedEffector joint, Transform target,float seconds) {
        if (!solver || !solver.solver.initiated || !target || !(seconds>0) || float.IsInfinity(seconds))
            throw new ArgumentException("Uninitialized solver or target");
        ik=solver;
        effector=ik.solver.GetEffector(joint);
        if (!effector.bone || effector.target) throw new InvalidOperationException("Effector unavailable");
        start=effector.bone.position; initial=effector.bone.rotation;
        goal=target; duration=seconds;
    }
    public void Apply(float dt) {
        if (!goal || !ik || effector.target || !(dt>0) || float.IsInfinity(dt))
            throw new InvalidOperationException("Lost IK binding");
        elapsed=Mathf.Min(duration,elapsed+dt);
        float weight=Mathf.SmoothStep(0f,1f,elapsed/duration);
        effector.position=Vector3.Lerp(start,goal.position,weight);
        effector.rotation=Quaternion.Slerp(initial,goal.rotation,weight);
        effector.positionWeight=1f;
        effector.rotationWeight=1f;
    }
    public float Error { get { return Vector3.Distance(effector.bone.position,goal.position); } }
    public bool Arrived(float metres,float degrees) {
        return elapsed>=duration && Error<=metres && Quaternion.Angle(effector.bone.rotation,goal.rotation)<=degrees;
    }
    public void Stop() { effector.positionWeight=effector.rotationWeight=0f; }
}
