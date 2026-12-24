using System;
public class SignalControl {
    static void Main() {
        foreach(string verb in "DROP LIE PLUGIN POUR PULL PUSH PUTOFF PUTON READ RINSE SCRUB SLEEP SQUEEZE TYPE WASH WIPE".Split(' ')) {
            var ids=new int[0];
            var rig=new NativeBindings(null,null,0,verb,ids,i=>null,op=>false);
            NativeSignals.Install(rig,0,verb,ids,()=>null);
            if(!ActionDriver.Covered(verb,m=>true,rig.HasSensor)) throw new Exception(verb);
            Console.WriteLine(verb+" channels registered");
        }
    }
}
