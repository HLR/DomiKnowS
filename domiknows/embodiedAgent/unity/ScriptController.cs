using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.AI;
using RootMotion.FinalIK;

// Adapter for a synchronized disposable player. Only the commit callback may
// advance the script cursor. Missing scene motion or sensors block execution.
public static class ScriptController {
    public static bool Start(UnityRig rig, FullBodyBipedIK ik, int cursor, string command,
        Func<int,Transform> resolve, Func<int,bool> commit, Func<NativeSignals.Frame> sample,
        IDictionary<string,NativeBindings.Motion> motions, int ticks) {
        if(!rig || !ik || cursor<0 || command==null || resolve==null || commit==null ||
           sample==null || motions==null || ticks<=0) return false;
        var line=Regex.Match(command,@"^\[(\w+)\](?:\s+<\w+>\s*\((?:\d+\.)?(\d+)\))*\s*$");
        if(!line.Success) return false;
        string verb=line.Groups[1].Value.ToUpperInvariant();
        var targets=line.Groups[2].Captures;
        var ids=new int[targets.Count];
        for(int i=0;i<ids.Length;i++)
            if(!Int32.TryParse(targets[i].Value,out ids[i]) || !resolve(ids[i])) return false;
        var binding=new NativeBindings(rig.avatar,ik,cursor,verb,ids,resolve,commit);
        NativeSignals.Install(binding,cursor,verb,ids,sample);
        foreach(var entry in motions) binding.AddMotion(entry.Key,entry.Value);
        return rig.BeginNative(binding,cursor,verb,ids,ticks);
    }
    public static bool ApproachHandle(NavMeshAgent agent,Collider handle,float reach,float shoulderHeight) {
        NavMeshPath path;
        return Approach.TryPath(agent,handle,reach,shoulderHeight,out path) && agent.SetPath(path);
    }
}
