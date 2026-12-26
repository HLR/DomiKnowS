// Add calls only to a separate, disposable diagnostic assembly.
using System;
using System.IO;
using System.Linq;
using Mono.Cecil;
using Mono.Cecil.Cil;
class BuildObserver {
    static void Main(string[] args) {
        if (args.Length != 3 || File.Exists(args[2])) throw new ArgumentException("Expected input, observer and new output");
        var resolver = new DefaultAssemblyResolver();
        resolver.AddSearchDirectory(Path.GetDirectoryName(Path.GetFullPath(args[0])));
        using (var player = AssemblyDefinition.ReadAssembly(args[0], new ReaderParameters { AssemblyResolver=resolver }))
        using (var module = AssemblyDefinition.ReadAssembly(args[1])) {
            var code = player.MainModule;
            var observer = module.MainModule.GetType("Observer");
            foreach (var name in new [] { "MarkActionStart", "MarkTermination", "AddNode", "set_transform" }) {
                var type = name == "AddNode" ? "StoryGenerator.Utilities.EnvironmentGraph" :
                    name == "set_transform" ? "StoryGenerator.Utilities.EnvironmentObject" : "StoryGenerator.Recording.Recorder";
                var method = code.GetType(type).Methods.Single(m => m.Name == name);
                var il = method.Body.GetILProcessor();
                var hook = code.ImportReference(observer.Methods.Single(m => m.Name ==
                    (name == "MarkActionStart" ? "Begin" : name == "MarkTermination" ? "End" : "Register")));
                var target = method.Body.Instructions.First();
                if (name == "set_transform") {
                    foreach (var ret in method.Body.Instructions.Where(i => i.OpCode == OpCodes.Ret).ToArray()) {
                        il.InsertBefore(ret, il.Create(OpCodes.Ldarg_0));
                        il.InsertBefore(ret, il.Create(OpCodes.Call, hook));
                    }
                } else {
                    if (name != "MarkTermination") il.InsertBefore(target, il.Create(OpCodes.Ldarg_1));
                    if (name == "MarkActionStart") il.InsertBefore(target, il.Create(OpCodes.Ldarg_2));
                    il.InsertBefore(target, il.Create(OpCodes.Call, hook));
                }
            }
            foreach(var pair in new[]{new[]{"<SelectObjects>", "IsSelectable", "Candidate"},
                                        new[]{"<walkOrRunTo>", "CalculatePath", "Route"}}){
                var machine=code.GetTypes().Single(t=>t.Name==(pair[2]=="Route" ? "<walkOrRunTo>d__51" : "<SelectObjects>d__31") && t.DeclaringType.Name==(pair[2]=="Route" ? "CharacterControl" : "ScriptExecutor"));
                var body=machine.Methods.Single(m=>m.Name=="MoveNext").Body;
                var call=body.Instructions.Single(i=>i.OpCode==OpCodes.Callvirt &&
                    ((MethodReference)i.Operand).Name==pair[1]);
                if(pair[2]=="Route"){
                    var pos=call.Previous.Previous;
                    if(pos.OpCode!=OpCodes.Ldfld || ((FieldReference)pos.Operand).Name!="pos")
                        throw new InvalidDataException("Unexpected legacy walk coroutine");
                    pos.OpCode=OpCodes.Ldflda;
                }
                call.OpCode=OpCodes.Call;
                call.Operand=code.ImportReference(observer.Methods.Single(m=>m.Name==pair[2]));
            }
            var actor=code.GetType("StoryGenerator.CharacterControl");
            var select=actor.Methods.Single(m=>m.Name=="SelectPosAndLookAt").Body;
            var calculate=select.Instructions.Single(i=>i.OpCode==OpCodes.Callvirt &&
                ((MethodReference)i.Operand).Name=="CalculatePath");
            var load=calculate.Previous.Previous;
            if(load.OpCode!=OpCodes.Ldloc_1) throw new InvalidDataException("Unexpected candidate");
            load.OpCode=OpCodes.Ldloca_S;
            load.Operand=select.Variables[1];
            calculate.OpCode=OpCodes.Call;
            calculate.Operand=code.ImportReference(observer.Methods.Single(m=>m.Name=="Route"));
            var executor=code.GetType("StoryGenerator.Utilities.ScriptExecutor");
            var points=executor.Methods.Single(m=>m.Name=="CalculateInteractionPositions" &&
                m.Parameters.Count==2).Body;
            var ilPoints=points.GetILProcessor();
            var retPoints=points.Instructions.Single(i=>i.OpCode==OpCodes.Ret);
            ilPoints.InsertBefore(retPoints,ilPoints.Create(OpCodes.Ldarg_1));
            ilPoints.InsertBefore(retPoints,ilPoints.Create(OpCodes.Call,
                code.ImportReference(observer.Methods.Single(m=>m.Name=="ApproachPoints"))));
            var iterator=executor.NestedTypes.Single(t=>t.Name=="<Execute>d__89");
            var loop=iterator.Methods.Single(m=>m.Name=="MoveNext").Body;
            var gate=loop.GetILProcessor();
            var invoke=loop.Instructions.Single(i=>i.Offset==0x52);
            if(((MethodReference)invoke.Operand).Name!="Invoke")throw new InvalidDataException();
            var at=invoke.Next;
            gate.InsertBefore(at,gate.Create(OpCodes.Ldloc_3));
            var stateType=code.GetType("StoryGenerator.Utilities.State");
            var actionType=code.GetType("StoryGenerator.Utilities.IAction");
            gate.InsertBefore(at,gate.Create(OpCodes.Callvirt,stateType.Methods.Single(m=>m.Name=="get_Action")));
            var line=gate.Create(OpCodes.Callvirt,actionType.Methods.Single(m=>m.Name=="get_ScriptLine"));
            var afterLine=gate.Create(OpCodes.Ldloc_2);
            gate.InsertBefore(at,gate.Create(OpCodes.Dup));
            gate.InsertBefore(at,gate.Create(OpCodes.Brtrue_S,line));
            gate.InsertBefore(at,gate.Create(OpCodes.Pop));
            gate.InsertBefore(at,gate.Create(OpCodes.Ldc_I4_M1));
            gate.InsertBefore(at,gate.Create(OpCodes.Br_S,afterLine));
            gate.InsertBefore(at,line);
            gate.InsertBefore(at,afterLine);
            gate.InsertBefore(at,gate.Create(OpCodes.Ldfld,executor.Fields.Single(f=>f.Name=="recorder")));
            gate.InsertBefore(at,gate.Create(OpCodes.Call,code.ImportReference(observer.Methods.Single(m=>m.Name=="Wrap"))));
            var placement=code.GetType("StoryGenerator.Utilities.GameObjectUtils").Methods.Single(
                m=>m.Name=="CalculatePutPositions" && m.Parameters.Count==5);
            var placementIL=placement.Body.GetILProcessor();
            var endPlacement=placement.Body.Instructions.Single(i=>i.OpCode==OpCodes.Ret);
            foreach(var parameter in placement.Parameters)
                placementIL.InsertBefore(endPlacement,placementIL.Create(OpCodes.Ldarg,parameter));
            placementIL.InsertBefore(endPlacement,placementIL.Create(OpCodes.Call,
                code.ImportReference(observer.Methods.Single(m=>m.Name=="SheetPosition"))));
            var putBack=executor.NestedTypes.Single(t=>t.Name=="<ProcessPutBack>d__65")
                .Methods.Single(m=>m.Name=="MoveNext").Body;
            var release=putBack.Instructions.Single(i=>i.Offset==0x17e);
            if(((MethodReference)release.Previous.Previous.Operand).Name!="AddScriptGameObject" ||
               putBack.Variables[6].VariableType!=stateType ||
               putBack.Variables[5].VariableType.FullName!="UnityEngine.GameObject")
                throw new InvalidDataException("Unexpected PUTOBJBACK successor");
            var fix=putBack.GetILProcessor();
            fix.InsertBefore(release,fix.Create(OpCodes.Ldloc,putBack.Variables[6]));
            fix.InsertBefore(release,fix.Create(OpCodes.Ldloc,putBack.Variables[5]));
            fix.InsertBefore(release,fix.Create(OpCodes.Call,code.ImportReference(
                observer.Methods.Single(m=>m.Name=="RestoreHand"))));
            var recursion=executor.NestedTypes.Single(t=>t.Name=="<ProcessRec>d__91")
                .Methods.Single(m=>m.Name=="MoveNext").Body;
            var atAction=recursion.Instructions.Single(i=>i.Offset==0xc7);
            if(((MethodReference)atAction.Operand).Name!="get_Action")throw new InvalidDataException();
            var tracer=recursion.GetILProcessor();
            var copyAction=tracer.Create(OpCodes.Dup);
            tracer.InsertAfter(atAction,copyAction);
            tracer.InsertAfter(copyAction,tracer.Create(OpCodes.Call,code.ImportReference(
                observer.Methods.Single(m=>m.Name=="TracePlanning"))));
            var walk=executor.NestedTypes.Single(t=>t.Name=="<ProcessWalkAction>d__48")
                .Methods.Single(m=>m.Name=="MoveNext").Body;
            foreach(var pair in new[]{new[]{0x89,0},new[]{0x122,1}}){
                var site=walk.Instructions.Single(i=>i.Offset==pair[0]);
                var hook=observer.Methods.Single(m=>m.Name==(pair[1]==0?"WalkTarget":"RoomMismatch"));
                walk.GetILProcessor().InsertAfter(site,walk.GetILProcessor().Create(OpCodes.Call,code.ImportReference(hook)));
            }
            var access=executor.Methods.Single(m=>m.Name=="IsOpenablePosition").Body.Instructions.Single(i=>i.Offset==0x33);
            if(!access.Operand.ToString().Contains("HandInteraction"))throw new InvalidDataException();
            access.OpCode=OpCodes.Call;
            access.Operand=code.ImportReference(observer.Methods.Single(m=>m.Name=="ResolveSwitch"));
            player.Write(args[2]);
        }
    }
}
