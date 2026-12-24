using System;
using UnityEngine;

// Attach to a disposable avatar with a qualified motion library.
// BindScene resolves instance IDs, IK targets, channels and applicable clips.
public sealed class UnityRig : MonoBehaviour, IActionRig {
    public Animator avatar;
    public Func<int,string,int[],bool> BindScene;
    public Func<string,bool> ReadSensor;
    public Func<int,bool> CommitState;
    public Action<bool> Finished;
    ActionDriver active;
    NativeBindings native;
    bool pending;
    public bool BeginNative(NativeBindings binding,int operation,string verb,int[] ids,int ticks) {
        if (active!=null || binding==null || Finished==null || !avatar || !avatar.isActiveAndEnabled ||
            !binding.Owns(avatar)) return false;
        var driver=new ActionDriver(binding);
        if (!driver.Begin(operation,verb,ids,ticks)) return false;
        native=binding;
        native.Subscribe(AfterNativeSolve);
        active=driver;
        pending=false;
        return true;
    }
    string prefix;
    bool started;
    public bool Begin(int operation, string verb, int[] ids, int ticks) {
        if (active!=null || !avatar || !avatar.isActiveAndEnabled ||
            BindScene==null || ReadSensor==null || CommitState==null || Finished==null) return false;
        avatar.updateMode=AnimatorUpdateMode.AnimatePhysics;
        var driver=new ActionDriver(this);
        if (!driver.Begin(operation,verb,ids,ticks)) return false;
        active=driver;
        return true;
    }
    public bool Bind(int operation,string verb,int[] ids) {
        prefix="Base Layer."+verb+".";
        return BindScene(operation,verb,ids);
    }
    public bool Sense(string channel) {
        if (started && channel=="tracking_valid" && !avatar.isActiveAndEnabled) return false;
        return ReadSensor(channel);
    }
    public bool StartMotion(string motion) {
        int state=Animator.StringToHash(prefix+motion);
        if (!avatar.HasState(0,state)) return false;
        avatar.speed=1f;
        avatar.Play(state,0,0f);
        started=true;
        return true;
    }
    public void StopMotion() { avatar.speed=0f; started=false; }
    public bool Commit(int operation) { return CommitState(operation); }
    void FixedUpdate() {
        if (active==null) return;
        if (native!=null) {
            try {
                if (pending) throw new InvalidOperationException("No solver observation between steps");
                native.BeforeSolve(Time.fixedDeltaTime);
                pending=true;
            } catch (Exception e) { Debug.LogException(e); EndNative(false); }
            return;
        }
        bool? result;
        try { result=active.Step(); }
        catch (Exception e) { Debug.LogException(e); StopMotion(); result=false; }
        if (result.HasValue) { active=null; Finished(result.Value); }
    }
    // Called after FinalIK solves the avatar. Do not advance on rendered frames
    // that did not have a new physics step.
    public void AfterNativeSolve() {
        if (native==null || !pending) return;
        pending=false;
        bool? result;
        try { result=active.Step(); }
        catch (Exception e) { Debug.LogException(e); result=false; }
        if (result.HasValue) EndNative(result.Value);
    }
    void EndNative(bool result) {
        var previous=native;
        active=null; native=null; pending=false;
        previous.Unsubscribe(AfterNativeSolve);
        previous.StopMotion();
        Finished(result);
    }
    void OnDisable() { if (native!=null) EndNative(false); }
}
