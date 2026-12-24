// Inspect the avatar in an isolated player after scene expansion.
using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;

public static class RigInventory {
    static bool ran;
    public static void Run() {
        string directory=Environment.GetEnvironmentVariable("VH_RIG_REPORT");
        if (ran || String.IsNullOrEmpty(directory)) return;
        ran=true;
        using (var file=new StreamWriter(Path.Combine(directory,"inventory.tsv"))) {
            foreach(var a in UnityEngine.Object.FindObjectsOfType<Animator>()) {
                var controller=a.runtimeAnimatorController;
                file.WriteLine("avatar\t"+a.name+"\t"+a.isHuman+"\t"+(controller?controller.name:"none"));
                if (a.isHuman) {
                    foreach(var b in new[]{HumanBodyBones.RightHand,HumanBodyBones.LeftHand,HumanBodyBones.Head,HumanBodyBones.Hips}) {
                        var bone=a.GetBoneTransform(b);
                        file.WriteLine("bone\t"+b+"\t"+(bone?bone.name:"missing"));
                    }
                }
                if (!controller) continue;
                var seen=new HashSet<string>();
                foreach(var clip in controller.animationClips)
                    if(seen.Add(clip.name)) file.WriteLine("clip\t"+clip.name+"\t"+clip.length);
                foreach(var p in a.parameters) file.WriteLine("parameter\t"+p.name);
            }
            var types=new Dictionary<string,int>();
            foreach(var m in UnityEngine.Object.FindObjectsOfType<MonoBehaviour>()) {
                if(!m) continue;
                string t=m.GetType().FullName;
                types[t]=types.ContainsKey(t)?types[t]+1:1;
            }
            foreach(var pair in types) file.WriteLine("component\t"+pair.Key+"\t"+pair.Value);
            foreach(var c in Resources.FindObjectsOfTypeAll<AnimationClip>()) file.WriteLine("loaded\t"+c.name);
        }
    }
}
