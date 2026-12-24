using System;
using System.Collections.Generic;
using RootMotion.FinalIK;
using UnityEngine;

// A binding is scoped to one operation on one disposable clone.
// Actuator callbacks are installed by the scene's grasp, attachment or appliance controller.
public sealed class NativeBindings : IActionRig {
    public sealed class Motion {
        public string state;
        public Transform anchor;
        public FullBodyBipedEffector joint=FullBodyBipedEffector.RightHand;
        public float seconds, metres, degrees;
        public Func<bool> actuate;
        public Action stop;
    }
    readonly Animator avatar;
    readonly FullBodyBipedIK ik;
    readonly int operation;
    readonly string verb;
    readonly int[] ids;
    readonly Transform[] objects;
    readonly Func<int,Transform> resolve;
    readonly Func<int,bool> commit;
    readonly Dictionary<string,Motion> motions=new Dictionary<string,Motion>();
    readonly Dictionary<string,Func<bool>> sensors=new Dictionary<string,Func<bool>>();
    NativeReach reach;
    Motion current;
    bool bound, advanced;
    public bool Owns(Animator actor) { return actor==avatar; }
    public bool HasSensor(string channel) { return sensors.ContainsKey(channel); }
    public void Subscribe(IKSolver.UpdateDelegate callback) { ik.solver.OnPostUpdate+=callback; }
    public void Unsubscribe(IKSolver.UpdateDelegate callback) { ik.solver.OnPostUpdate-=callback; }
    int state;
    public NativeBindings(Animator actor, FullBodyBipedIK solver, int index, string action,
                          int[] targets, Func<int,Transform> lookup, Func<int,bool> persist) {
        avatar=actor; ik=solver; operation=index; verb=action; resolve=lookup; commit=persist;
        ids=(int[])targets.Clone();
        objects=Array.ConvertAll(ids,i=>lookup(i));
    }
    public void AddMotion(string name,Motion motion) {
        if(bound || motion==null || (!motion.anchor && String.IsNullOrEmpty(motion.state) && motion.actuate==null))
            throw new ArgumentException("Missing actuator");
        motions.Add(name,motion);
    }
    public void AddSensor(string channel,Func<bool> signal) {
        if(bound || signal==null) throw new ArgumentException("Missing sensor");
        sensors.Add(channel,signal);
    }
    bool Valid() {
        if(!ik || !ik.isActiveAndEnabled || !ik.solver.initiated || !avatar || !avatar.isHuman ||
           !avatar.isActiveAndEnabled || avatar.transform!=ik.transform) return false;
        for(int i=0;i<ids.Length;i++)
            if(!objects[i] || !objects[i].gameObject.activeInHierarchy || resolve(ids[i])!=objects[i]) return false;
        return true;
    }
    public bool Bind(int index,string action,int[] targets) {
        if(bound || index!=operation || verb!=action || targets.Length!=ids.Length || !Valid() || commit==null)
            return false;
        for(int i=0;i<ids.Length;i++) if(targets[i]!=ids[i]) return false;
        if(!sensors.ContainsKey("forbidden_contact") || !sensors.ContainsKey("tracking_valid")) return false;
        if(!ActionDriver.Covered(verb,motions.ContainsKey,sensors.ContainsKey)) return false;
        foreach(var m in motions.Values) {
            if(!String.IsNullOrEmpty(m.state) && !avatar.HasState(0,Animator.StringToHash(m.state))) return false;
            if(m.anchor && (!(m.seconds>0) || !(m.metres>0) || !(m.degrees>0) ||
               float.IsInfinity(m.seconds+m.metres+m.degrees))) return false;
        }
        bound=true;
        return sensors["tracking_valid"]() && !sensors["forbidden_contact"]();
    }
    public bool StartMotion(string motion) {
        if(!bound || !Valid() || current!=null || !motions.TryGetValue(motion,out current)) return false;
        advanced=false;
        if(!String.IsNullOrEmpty(current.state)) {
            state=Animator.StringToHash(current.state);
            avatar.Play(state,0,0);
        }
        if(current.anchor) reach=new NativeReach(ik,current.joint,current.anchor,current.seconds);
        return current.actuate==null || current.actuate();
    }
    public void BeforeSolve(float dt) {
        if(current==null || !Valid()) throw new InvalidOperationException("Lost scene binding");
        if(reach!=null) reach.Apply(dt);
        advanced=true;
    }
    public bool Sense(string channel) {
        if(!bound || !Valid()) return channel=="forbidden_contact";
        if(channel=="tracking_valid") return advanced && sensors[channel]();
        if(channel=="forbidden_contact") return sensors[channel]();
        if(current!=null) {
            if(!advanced || (reach!=null && !reach.Arrived(current.metres,current.degrees))) return false;
            if(!String.IsNullOrEmpty(current.state) && avatar.GetCurrentAnimatorStateInfo(0).fullPathHash!=state)
                return false;
        }
        return sensors[channel]();
    }
    public void StopMotion() {
        if(reach!=null) reach.Stop();
        if(current!=null && current.stop!=null) current.stop();
        current=null; reach=null;
    }
    public bool Commit(int index) {
        if(!bound || index!=operation || !Valid() || !sensors["tracking_valid"]() ||
            sensors["forbidden_contact"]()) return false;
        bound=false;
        return commit(index);
    }
}
