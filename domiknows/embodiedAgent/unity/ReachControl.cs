// Disposable player only. Measure solved bones against a nearby reference target.
using System;
using System.IO;
using System.Globalization;
using UnityEngine;
using RootMotion.FinalIK;
public static class ReachControl {
    static bool ran;
    public static void Run() {
        if(ran) return;
        var ik=UnityEngine.Object.FindObjectOfType<FullBodyBipedIK>();
        if(!ik || !ik.solver.initiated) return;
        ran=true;
        using(var file=new StreamWriter("/app/virtualhome/rig15/reach.tsv")) {
            file.WriteLine("joint\ttick\terror_m\ttravel_m");
            foreach(var joint in new[]{FullBodyBipedEffector.RightHand,FullBodyBipedEffector.LeftHand}) {
                var eff=ik.solver.GetEffector(joint);
                var bone=eff.bone;
                Vector3 p=bone.position;
                var obj=new GameObject("diagnostic_effector");
                obj.transform.position=p+ik.transform.forward*.045f+Vector3.up*.03f;
                obj.transform.rotation=bone.rotation;
                var reach=new NativeReach(ik,joint,obj.transform,.2f);
                for(int i=0;i<=10;i++) {
                    if(i>0) {reach.Apply(.02f); ik.solver.Update();}
                    file.WriteLine(string.Format(CultureInfo.InvariantCulture,"{0}\t{1}\t{2:R}\t{3:R}",joint,i,reach.Error,Vector3.Distance(p,bone.position)));
                }
                reach.Stop();
                UnityEngine.Object.Destroy(obj);
            }
        }
    }
}
