using System;
using UnityEngine;

// Calibrated channels are read from one synchronized frame. Missing data must
// abort the clone, including missing negative conditions such as "no spill".
public static class NativeSignals {
    public abstract class Frame {
        public abstract bool Matches(int operation,string action,int[] ids);
        public abstract bool Flag(string name);
        public abstract float Value(string name);
        public float Read(string name) {
            float n=Value(name);
            if(float.IsInfinity(n)||float.IsNaN(n)) throw new InvalidOperationException(name);
            return n;
        }
    }
    public static void Install(NativeBindings rig,int index,string action,int[] ids,Func<Frame> sample) {
        int[] original=(int[])ids.Clone();
        Func<Frame> current=()=>{
            var frame=sample();
            if(frame==null || !frame.Matches(index,action,original))
                throw new InvalidOperationException("Stale instrument frame");
            return frame;
        };
        Action<string,Func<Frame,bool>> add=(name,test)=>rig.AddSensor(name,()=>test(current()));
        add("tracking_valid",f=>f.Flag("valid") && f.Flag("all_colliders"));
        add("forbidden_contact",f=>f.Flag("forbidden_contact"));
        switch(action) {
        case "DROP":
            add("held",f=>f.Flag("held"));
            add("free",f=>!f.Flag("held"));
            add("settled",f=>!f.Flag("held") && f.Flag("supported") && f.Read("stable_s")>=.1f);
            break;
        case "LIE":
            add("reachable_support",f=>f.Flag("reachable_support"));
            add("aligned",f=>f.Flag("support_aligned"));
            add("lying_supported",f=>f.Flag("lying") && f.Flag("supported"));
            break;
        case "SLEEP":
            add("lying_or_seated",f=>f.Flag("supported") && (f.Flag("lying")||f.Flag("seated")));
            add("supported_dwell",f=>f.Flag("supported") && (f.Flag("lying")||f.Flag("seated"))
                && f.Read("rest_goal_s")>0 && f.Read("rest_s")>=f.Read("rest_goal_s"));
            break;
        case "PLUGIN":
            add("unplugged_with_socket",f=>!f.Flag("connected") && f.Flag("socket_bound") && f.Flag("compatible"));
            add("aligned",f=>f.Flag("plug_aligned"));
            add("engaged",f=>f.Flag("engaged"));
            add("connected",f=>!f.Flag("plug_held") && f.Flag("engaged") && f.Flag("connected"));
            break;
        case "POUR":
            add("metered_source_ready",f=>f.Flag("source_ready") && f.Flag("receiver_bound") && f.Read("dose_goal_ml")>0);
            add("aligned",f=>f.Flag("stream_aligned"));
            add("flow_started",f=>f.Read("flow_ml_s")>0);
            add("dose_reached",f=>f.Read("loss_ml")>=f.Read("dose_goal_ml"));
            add("flow_stopped",f=>f.Read("flow_ml_s")==0 && f.Flag("upright"));
            add("mass_balanced",f=>f.Read("loss_ml")>0 && f.Read("gain_ml")>=0 && f.Read("drained_ml")>=0 &&
                f.Read("spill_ml")==0 && f.Read("balance_error_ml")>=0 &&
                Mathf.Abs(f.Read("loss_ml")-f.Read("gain_ml")-f.Read("drained_ml"))<=f.Read("balance_error_ml") &&
                Mathf.Abs(f.Read("loss_ml")-f.Read("dose_goal_ml"))<=f.Read("balance_error_ml"));
            break;
        case "PULL":
            add("pullable",f=>f.Flag("pullable"));
            add("held",f=>f.Flag("held"));
            add("pull_goal",f=>f.Flag("held") && f.Read("target_m")>0 && f.Read("pull_m")>=f.Read("target_m"));
            add("free",f=>!f.Flag("held"));
            break;
        case "READ":
            add("readable",f=>f.Flag("readable"));
            add("visible",f=>f.Flag("visible") && f.Flag("gaze_aligned"));
            add("read_verified",f=>f.Flag("visible") && f.Flag("gaze_aligned") &&
                f.Read("dwell_goal_s")>0 && f.Read("continuous_visible_s")>=f.Read("dwell_goal_s"));
            break;
        case "PUSH": case "TYPE":
            bool key=action=="TYPE";
            add(key?"input_ready":"pushable",f=>f.Flag(key?"device_ready":"pushable"));
            add(key?"key_contact":"contact",f=>f.Flag("contact"));
            add(key?"input_received":"push_goal",f=>key ? f.Flag("input_ack") && f.Read("new_keys")>0 :
                f.Read("target_m")>0 && f.Read("push_m")>=f.Read("target_m"));
            add("clear",f=>!f.Flag("contact"));
            break;
        case "PUTOFF":
            add("worn",f=>f.Flag("worn"));
            add("held",f=>f.Flag("held"));
            add("detached",f=>!f.Flag("worn"));
            add("held_clear",f=>!f.Flag("worn") && f.Flag("held") && f.Flag("site_free"));
            break;
        case "PUTON":
            add("held_and_site_free",f=>f.Flag("held") && f.Flag("site_free"));
            add("aligned",f=>f.Flag("site_aligned"));
            add("worn",f=>f.Flag("worn"));
            add("attached_free",f=>f.Flag("worn") && !f.Flag("held"));
            break;
        case "WASH": case "RINSE":
            add("water_available",f=>f.Flag("water_available"));
            add("wet",f=>f.Read("exposure_ml")>0);
            add("residue_clear",f=>f.Flag("residue_clear"));
            if(action=="WASH") add("soil_removed",f=>f.Flag("soil_removed"));
            else add("drained",f=>f.Flag("drained"));
            break;
        case "WIPE": case "SCRUB":
            bool wipe=action=="WIPE";
            add(wipe?"wipe_ready":"tool_ready",f=>f.Flag("tool_ready"));
            add("contact",f=>f.Flag("contact"));
            add(wipe?"surface_goal":"stroke_goal",f=>f.Read("contact_travel_m")>0 &&
                (wipe?f.Flag("surface_goal"):f.Read("stroke_goal")>0 && f.Read("strokes")>=f.Read("stroke_goal")));
            add("clear",f=>!f.Flag("contact"));
            break;
        case "SQUEEZE":
            add("dispenser_held",f=>f.Flag("held") && f.Flag("dispenser"));
            add("dispensed",f=>f.Read("loss_ml")>0);
            add("flow_stopped",f=>f.Read("flow_ml_s")==0);
            break;
        default: throw new ArgumentException("Unsupported native verb");
        }
    }
}
