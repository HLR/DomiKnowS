// Diagnostic fixtures only. The flap is a child of a bound paper instance.
// The physical key sensor feeds a local, isolated component on the bound CPU.
using System;
using System.IO;
using UnityEngine;

public sealed class ReceiverTerminal : MonoBehaviour {
    public BoxCollider key;
    public string buffer="";
    public float bottom;
    bool down;
    void FixedUpdate(){
        if(!key)return;
        var pressed=key.bounds.center.y<=bottom+.0001f;
        if(!down && pressed)buffer+="x";
        down=pressed;
    }
}

public sealed partial class Observer {
    sealed partial class LiveTool {
        Transform hinge;
        Quaternion closed;
        BoxCollider flap,cap;
        ReceiverTerminal terminal;
        Vector3 home;
        string previous;
        int linked;
        bool BindFlap(Bounds b){
            var n=Identify(target);
            var sheet=target.GetComponent<BoxCollider>();
            if(!sheet || !sheet.enabled || sheet.isTrigger)return Stop("missing envelope surface");
            b=sheet.bounds;
            if(!Receivers || n==null || n.class_name!="paper" || Instance(n.id)!=target ||
               b.size.y>.012f || b.size.x<.1f || b.size.z<.1f)return Stop("invalid envelope body");
            hinge=target.Find("CalibratedEnvelopeHinge");
            closed=Quaternion.LookRotation(Vector3.ProjectOnPlane(target.forward,Vector3.up),Vector3.up);
            // Fold towards the accessible edge of a desk, away from the back wall.
            if((closed*Vector3.forward).x<0)closed*=Quaternion.Euler(0,180,0);
            var width=Mathf.Abs(sheet.size.x*target.lossyScale.x);
            var depth=Mathf.Abs(sheet.size.z*target.lossyScale.z);
            if(width<.1f || depth<.1f)return Stop("invalid sheet axes");
            if(verb=="OPEN" && !hinge){
                var root=new GameObject("CalibratedEnvelopeHinge").transform;
                root.position=new Vector3(b.center.x,b.max.y+.003f,b.center.z);
                root.rotation=closed;
                root.SetParent(target,true);
                var leaf=new GameObject("EnvelopeFlap");
                leaf.transform.rotation=closed;
                leaf.transform.position=root.position+root.forward*(depth*.15f);
                leaf.transform.SetParent(root,true);
                flap=leaf.AddComponent<BoxCollider>();
                flap.size=new Vector3(.7f*width,.001f,.3f*depth);
                hinge=root;
                Physics.SyncTransforms();
            }
            if(!hinge)return Stop("missing envelope hinge");
            flap=hinge.GetComponentInChildren<BoxCollider>();
            if(!flap || !flap.enabled)return Stop("missing envelope flap");
            Audit("flap-bind\t"+n.id+"\t"+Vec27(b.size)+"\t"+Vec27(flap.bounds.size));
            return true;
        }
        float Opening(){
            if(!hinge || !flap || !flap.transform.IsChildOf(target))return -1;
            return Vector3.SignedAngle(closed*Vector3.forward,flap.transform.position-hinge.position,closed*Vector3.left);
        }
        void Fold(){
            var next=Mathf.MoveTowards(Opening(),verb=="OPEN"?110f:0f,2f);
            var prior=hinge.rotation;
            float start=Opening(),closest=float.PositiveInfinity,pad=0;
            // Bound every subinterval instead of inflating a full two-degree arc.
            for(int sub=0;sub<=8;sub++){
            var angle=Mathf.Lerp(start,next,sub/8f);
            hinge.rotation=closed*Quaternion.AngleAxis(-angle,Vector3.right);
            Physics.SyncTransforms();
            var size=Vector3.Scale(flap.size,flap.transform.lossyScale);
            var ext=new Vector3(Mathf.Abs(size.x),Mathf.Abs(size.y),Mathf.Abs(size.z))*.5f;
            // Expand by a bound on the tip travel over this angular sample.
            pad=(2f*ext.z+2f*ext.y)*.25f*Mathf.Deg2Rad+.001f;
            ext+=Vector3.one*pad;

            foreach(var bone in agent.GetComponentsInChildren<Transform>()){
                var gap=Vector3.Distance(flap.ClosestPoint(bone.position),bone.position);
                closest=Mathf.Min(closest,gap);
            }
            if(float.IsInfinity(closest) || closest<.18f+pad){Stop("avatar close to moving flap");return;}
            foreach(var c in Physics.OverlapBox(flap.bounds.center,ext,flap.transform.rotation,~0,QueryTriggerInteraction.Ignore)){
                if(c==flap || c==target.GetComponent<BoxCollider>())continue;
                Audit("flap-block\t"+Vec27(flap.bounds.center)+"\t"+c.name+"\t"+Vec27(c.bounds.center)+"\t"+Vec27(c.bounds.size));
                hinge.rotation=prior;Physics.SyncTransforms();
                Stop("flap obstructed by "+c.name);return;
            }
            }
            Audit("flap-step\t"+index+"\t"+verb+"\t"+ticks+"\t"+Opening()+"\t"+closest+"\t"+pad+"\t"+Vec27(hinge.position)+"\t"+Vec27(flap.bounds.center));
            if(ticks==1 || Mathf.Abs(next-(verb=="OPEN"?110f:0f))<.1f)
                Audit("flap-sweep\t"+index+"\t"+verb+"\t"+ticks+"\t"+Opening());
        }

        bool BindKeyboard(Bounds b){
            var n=Identify(target);
            if(!Receivers || n==null || n.class_name!="keyboard" || !File.Exists(path+".links"))return Stop("no connected keyboard acknowledgement");
            int cpu=-1;
            foreach(var line in File.ReadAllLines(path+".links")){
                var f=line.Split(' ');
                if(int.Parse(f[0])!=n.id)continue;
                if(cpu!=-1)return Stop("ambiguous input");
                cpu=int.Parse(f[1]);
            }
            if(cpu<0 || !Instance(cpu))return Stop("unbound keyboard");
            bool powered=false;
            var plan=Plan();
            for(int i=0;i<index;i++){
                var step=plan[i].Split('\t');
                if(int.Parse(step[1])!=cpu)continue;
                if(step[0]=="SWITCHON")powered=true;
                if(step[0]=="SWITCHOFF")powered=false;
            }
            if(!powered || Vector3.Distance(target.position,Instance(cpu).position)>2f)return Stop("no switched computer");
            RaycastHit first;
            if(!Physics.Raycast(b.center+Vector3.up*(b.extents.y+.04f),Vector3.down,out first,b.size.y+.05f,~0,QueryTriggerInteraction.Ignore)
                || !HeldQuery.Owns(first.collider,target))return Stop("no exposed keyboard key");
            home=first.point+Vector3.up*.008f;
            if(Physics.CheckBox(home,Vector3.one*.006f,Quaternion.identity,~0,QueryTriggerInteraction.Ignore))return Stop("key obstructed");
            var key=new GameObject("InstrumentedKey");
            key.transform.position=home;
            key.transform.SetParent(target,true);
            cap=key.AddComponent<BoxCollider>();
            cap.size=new Vector3(.011f,.004f,.011f);
            terminal=Instance(cpu).gameObject.AddComponent<ReceiverTerminal>();
            terminal.key=cap;terminal.bottom=home.y-.005f;
            previous=terminal.buffer;
            linked=cpu;
            Physics.SyncTransforms();
            Audit("keyboard-bind\t"+n.id+"\t"+cpu+"\t"+Vec27(home));
            return true;
        }
        void PressKey(){
            if(!cap || !terminal || !Instance(linked) || terminal.transform!=Instance(linked) ||
               !cap.transform.IsChildOf(target)){Stop("lost keyboard binding");return;}
            if(phase=="reach_keys"){
                RaycastHit h;
                contact=Physics.Raycast(home+Vector3.up*.02f,Vector3.down,out h,.025f,~0,QueryTriggerInteraction.Ignore) && h.collider==cap;
                if(!contact)Stop("missed key");
                return;
            }
            var depth=Mathf.MoveTowards(press,phase=="type"?.005f:0f,.001f);
            cap.transform.position=home-Vector3.up*depth;
            Physics.SyncTransforms();
            press=home.y-cap.bounds.center.y;
            if(phase=="type" && terminal.buffer==previous+"x"){
                keys=1;
                Audit("input-ack\t"+linked+"\t"+press+"\t"+terminal.buffer.Length);
            }
            if(phase=="retract" && Mathf.Abs(press)<.00001f){press=0;contact=false;}
        }
    }
}

