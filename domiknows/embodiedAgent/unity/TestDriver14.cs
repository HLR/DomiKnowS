using System;

class TestDriver14 : IActionRig {
    public bool blocked, waiting, committed;
    public bool Bind(int op,string verb,int[] ids) { return true; }
    public bool Sense(string signal) {
        if (signal=="forbidden_contact") return blocked;
        return !waiting || signal=="tracking_valid";
    }
    public bool StartMotion(string motion) { return motion.Length>0; }
    public void StopMotion() {}
    public bool Commit(int operation) { committed=true; return true; }
    static void Check(bool ok) { if (!ok) throw new Exception("Driver test failed"); }
    static void Main() {
        int checks=0;
        foreach (var verb in "DROP LIE PLUGIN POUR PULL PUSH PUTOFF PUTON READ RINSE SCRUB SLEEP SQUEEZE TYPE WASH WIPE".Split(' ')) {
            var ids=verb=="POUR" ? new[]{1,2} : verb=="SLEEP" ? new int[0] : new[]{1};
            foreach (var mode in new[]{"complete","blocked","timeout","wrong arity"}) {
                var rig=new TestDriver14();
                var driver=new ActionDriver(rig);
                checks++;
                if (mode=="wrong arity") { Check(!driver.Begin(1,verb,new[]{1,2,3},12)); continue; }
                Check(driver.Begin(1,verb,ids,12));
                rig.blocked=mode=="blocked"; rig.waiting=mode=="timeout";
                bool? done=null;
                for(int i=0;i<12 && done==null;i++) done=driver.Step();
                Check(done==(mode=="complete") && rig.committed==done);
            }
        }
        Console.WriteLine(checks+" controller contract checks passed");
    }
}
