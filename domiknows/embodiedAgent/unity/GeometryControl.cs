// Run only in a dedicated calibration player. Never bind to a benchmark scene.
using UnityEngine;
using System.IO;
using System.Globalization;
public static class GeometryControl {
    static bool ran;
    public static void Run() {
        if (ran) return;
        ran=true;
        var a=new GameObject("reference A");
        var b=new GameObject("reference B");
        try {
            var lhs=a.AddComponent<BoxCollider>();
            var rhs=b.AddComponent<BoxCollider>();
            lhs.size=rhs.size=Vector3.one;
            using (var file=new StreamWriter("/app/virtualhome/control14/reference.tsv")) {
                file.WriteLine("origin_m\texpected_m\tmeasured_m\tpenetrating");
                foreach (float origin in new float[] {0, 10, 50}) {
                    foreach (float gap in new float[] {-.05f,-.005f,-.001f,.001f,.005f,.05f}) {
                        var p=new Vector3(origin,0,0);
                        var q=p+Vector3.right*(1f+gap);
                        float depth;
                        Vector3 normal;
                        bool hit=Physics.ComputePenetration(lhs,p,Quaternion.identity,
                            rhs,q,Quaternion.identity,out normal,out depth);
                        var x=Physics.ClosestPoint(q,lhs,p,Quaternion.identity);
                        var y=Physics.ClosestPoint(p,rhs,q,Quaternion.identity);
                        float value=hit ? -depth : Vector3.Distance(x,y);
                        file.WriteLine(string.Format(CultureInfo.InvariantCulture,
                            "{0:R}\t{1:R}\t{2:R}\t{3}", origin,gap,value,hit));
                    }
                }
            }
        } finally {
            a.SetActive(false); b.SetActive(false);
            UnityEngine.Object.Destroy(a); UnityEngine.Object.Destroy(b);
        }
    }
}
