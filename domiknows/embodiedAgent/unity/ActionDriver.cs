using System;
using System.Collections.Generic;

// One driver per disposable player. Rig signals must come from the bound
// objects and be reset for each action. Never commit a timed-out clone.
public interface IActionRig {
    bool Bind(int operation, string verb, int[] targets);
    bool Sense(string channel);
    bool StartMotion(string motion);
    void StopMotion();
    bool Commit(int operation);
}

public sealed class ActionDriver {
    sealed class Recipe {
        public int Count;
        public string Ready;
        public string[] Phases;
        public Recipe(int count, string ready, params string[] phases) {
            Count=count; Ready=ready; Phases=phases;
        }
    }
    static readonly Dictionary<string,Recipe> recipes = new Dictionary<string,Recipe> {
        {"OPEN",new Recipe(1,"flap_closed","raise:flap_open")},
        {"CLOSE",new Recipe(1,"flap_open","lower:flap_closed")},
        {"DROP",new Recipe(1,"held","release:free","wait:settled")},
        {"LIE",new Recipe(1,"reachable_support","align:aligned","lie_down:lying_supported")},
        {"PLUGIN",new Recipe(1,"unplugged_with_socket","align_plug:aligned","insert_plug:engaged","release_plug:connected")},
        {"POUR",new Recipe(2,"metered_source_ready","aim:aligned","tilt:flow_started","dispense:dose_reached","upright:flow_stopped","wait:mass_balanced")},
        {"PULL",new Recipe(1,"pullable","grasp:held","pull:pull_goal","release:free")},
        {"PUSH",new Recipe(1,"pushable","reach:contact","press:push_goal","retract:clear")},
        {"PUTOFF",new Recipe(1,"worn","grasp:held","detach:detached","remove:held_clear")},
        {"PUTON",new Recipe(1,"held_and_site_free","align_wearable:aligned","attach:worn","release:attached_free")},
        {"RINSE",new Recipe(1,"water_available","under_stream:wet","rinse:residue_clear","drain:drained")},
        {"SCRUB",new Recipe(1,"tool_ready","contact:contact","scrub:stroke_goal","withdraw:clear")},
        {"SLEEP",new Recipe(0,"lying_or_seated","rest:supported_dwell")},
        {"SQUEEZE",new Recipe(1,"dispenser_held","compress:dispensed","relax:flow_stopped")},
        {"READ",new Recipe(1,"readable","orient:visible","dwell:read_verified")},
        {"TYPE",new Recipe(1,"input_ready","reach_keys:key_contact","type:input_received","retract:clear")},
        {"WASH",new Recipe(1,"water_available","wet:wet","wash:soil_removed","rinse:residue_clear")},
        {"WIPE",new Recipe(1,"wipe_ready","contact:contact","wipe:surface_goal","withdraw:clear")}
    };
    public static bool Covered(string verb,Func<string,bool> motion,Func<string,bool> sense) {
        Recipe r;
        if(!recipes.TryGetValue(verb,out r) || !sense(r.Ready)) return false;
        foreach(var step in r.Phases) {
            string[] parts=step.Split(':');
            if(!motion(parts[0]) || !sense(parts[1])) return false;
        }
        return true;
    }
    IActionRig rig;
    Recipe recipe;
    int index, operation, remaining;
    bool running;
    public ActionDriver(IActionRig rig) { this.rig=rig; }
    public bool Begin(int op,string verb,int[] ids,int limit) {
        if (running || op<0 || limit<1 || ids==null || !recipes.TryGetValue(verb,out recipe)
            || ids.Length!=recipe.Count || new HashSet<int>(ids).Count!=ids.Length
            || !rig.Bind(op,verb,(int[])ids.Clone()) || !rig.Sense(recipe.Ready)) return false;
        index=0; operation=op; remaining=limit;
        return StartPhase();
    }
    bool StartPhase() {
        running=rig.StartMotion(recipe.Phases[index].Split(':')[0]);
        if (!running) rig.StopMotion();
        return running;
    }
    // Called after exactly one physics step. null means another step is needed.
    public bool? Step() {
        if (!running) throw new InvalidOperationException();
        remaining--;
        if (!rig.Sense("tracking_valid") || rig.Sense("forbidden_contact")) {
            running=false; rig.StopMotion(); return false;
        }
        if (rig.Sense(recipe.Phases[index].Split(':')[1])) {
            rig.StopMotion(); running=false;
            if (++index==recipe.Phases.Length) return rig.Commit(operation);
            if (remaining==0 || !StartPhase()) return false;
        } else if (remaining==0) {
            rig.StopMotion(); running=false; return false;
        }
        return null;
    }
}
