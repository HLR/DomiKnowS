// Instrumented wrist/button control in an isolated test player. No benchmark effects.
using System;
using System.IO;
using UnityEngine;
using RootMotion.FinalIK;

public static class KeyControl {
    static bool ran;
    static float Depth(SphereCollider tip,Transform hand,BoxCollider box) {
        Vector3 normal; float overlap;
        return Physics.ComputePenetration(tip,hand.position,hand.rotation,box,box.transform.position,
            box.transform.rotation,out normal,out overlap) ? overlap : 0f;
    }
    public static void Run() {
        var ik=UnityEngine.Object.FindObjectOfType<FullBodyBipedIK>();
        if(ran || !ik || !ik.solver.initiated) return;
        ran=true;
        var avatar=ik.GetComponent<Animator>();
        var hand=ik.solver.rightHandEffector.bone;
        using(var file=new StreamWriter("/app/virtualhome/rig15/buttons.tsv")) {
            file.WriteLine("verb\tobstructed\tcommitted\tpeak_m\tsolver_steps");
            foreach(string verb in new[]{"TYPE","PUSH"}) foreach(bool obstructed in new[]{false,true}) {
                var start=hand.position;
                var forward=ik.transform.forward;
                var key=new GameObject("reference_key").AddComponent<BoxCollider>();
                var stop=new GameObject("obstacle").AddComponent<BoxCollider>();
                var tip=new GameObject("touch_probe").AddComponent<SphereCollider>();
                key.size=stop.size=new Vector3(.06f,.06f,.01f);
                key.transform.rotation=stop.transform.rotation=ik.transform.rotation;
                key.transform.position=start+forward*.06f;
                stop.transform.position=start+forward*(obstructed?.025f:.15f);
                tip.radius=.01f;
                var targets=new GameObject[3];
                float peak=0f;
                bool committed=false;
                var binding=new NativeBindings(avatar,ik,0,verb,new[]{1},i=>i==1?key.transform:null,
                    op=>committed=(op==0 && peak>.005f));
                bool typing=verb=="TYPE";
                string[] phases={typing?"reach_keys":"reach",typing?"type":"press","retract"};
                float[] distances={.047f,.053f,0f};
                for(int i=0;i<3;i++) {
                    var anchor=targets[i]=new GameObject(phases[i]);
                    anchor.transform.position=start+forward*distances[i];
                    anchor.transform.rotation=hand.rotation;
                    binding.AddMotion(phases[i],new NativeBindings.Motion {anchor=anchor.transform,
                        seconds=.16f,metres=.001f,degrees=5f});
                }
                binding.AddSensor("tracking_valid",()=>hand && tip && stop && key);
                binding.AddSensor("forbidden_contact",()=>Depth(tip,hand,stop)>0);
                binding.AddSensor(typing?"input_ready":"pushable",()=>key.enabled && Depth(tip,hand,key)==0);
                binding.AddSensor(typing?"key_contact":"contact",()=>Depth(tip,hand,key)>0);
                binding.AddSensor(typing?"input_received":"push_goal",()=>Depth(tip,hand,key)>.005f);
                binding.AddSensor("clear",()=>Depth(tip,hand,key)==0);
                var driver=new ActionDriver(binding);
                bool? done=driver.Begin(0,verb,new[]{1},40)?(bool?)null:false;
                int steps=0;
                while(done==null && steps<40) {
                    binding.BeforeSolve(.02f);
                    ik.solver.Update();
                    peak=Mathf.Max(peak,Depth(tip,hand,key));
                    done=driver.Step(); steps++;
                }
                file.WriteLine(verb+"\t"+obstructed+"\t"+committed+"\t"+peak+"\t"+steps);
                foreach(var obj in targets) UnityEngine.Object.Destroy(obj);
                foreach(var part in new Collider[]{key,stop,tip}) {
                    part.enabled=false;
                    UnityEngine.Object.Destroy(part.gameObject);
                }
            }
        }
    }
}
