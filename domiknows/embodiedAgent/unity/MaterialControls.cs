using UnityEngine;
using System.IO;

// Enabled exclusively in an isolated control player.
public sealed class MaterialControls {
    static bool initialized;
    Rigidbody[] probes;
    int count;
    public void Test(StreamWriter writer) {
        if(initialized) return;
        initialized=true;
        var origin=new Vector3(100,50,100);
        if(Physics.CheckBox(origin,new Vector3(18,5,12))) return;
        var platform=new GameObject("Test");
        platform.transform.position=origin-Vector3.up*.05f;
        platform.AddComponent<BoxCollider>().size=new Vector3(32,.1f,20);
        probes=new Rigidbody[24];
        for (int i=0;i<24;i++){
            var go=new GameObject("Probe");
            go.transform.position=origin+new Vector3(-5,i<12 && i%3==2?.55f:.05f,(i-12)*.76f);
            var col=go.AddComponent<BoxCollider>();
            col.size=Vector3.one*.1f;
            if(i<12 && i%3==1) {
                var m=new PhysicMaterial("Zero");
                m.dynamicFriction=m.staticFriction=0;
                m.frictionCombine=PhysicMaterialCombine.Minimum;
                col.sharedMaterial=m;
            }
            var body=go.AddComponent<Rigidbody>();
            body.mass=i%12<6?.1f:1f;
            body.constraints=RigidbodyConstraints.FreezeRotation;
            probes[i]=body;
        }
        var c=new GameObject("ReadDefault").AddComponent<BoxCollider>();
        c.enabled=false;
        var material=c.material;
        writer.WriteLine("defaults\t"+Application.unityVersion+"\t"+Physics.gravity.ToString("F6")+"\t"+
            (material?material.dynamicFriction+" "+material.staticFriction+" "+material.bounciness+" "+material.frictionCombine+" "+material.bounceCombine:"null"));
    }
    public void Measure(StreamWriter writer) {
        if(writer==null || probes==null || count>=90)return;
        for(int i=0;i<24;i++){
            var rb=probes[i];
            if(i<12 && count==10 && i%3!=2) rb.velocity=Vector3.right*2;
            if(i>=12 && count>=20 && count<60)
                rb.AddForce(Vector3.right*9.81f*(.9f+.1f*(i%6)),ForceMode.Acceleration);
            writer.WriteLine("test\t"+count+"\t"+i+"\t"+rb.velocity.x+"\t"+rb.velocity.y+"\t"+(rb.position.y-50)+"\t"+(rb.position.x-95)+"\t"+rb.inertiaTensor.ToString("F8"));
        }
        count++;
    }
}
