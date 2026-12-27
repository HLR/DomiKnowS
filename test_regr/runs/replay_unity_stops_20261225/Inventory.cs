// Read the available command vocabulary without loading or modifying the players.
using System;
using System.Linq;
using Mono.Cecil;

class Inventory {
    static void Main(string[] paths) {
        foreach(string path in paths) {
            using(var module = ModuleDefinition.ReadModule(path)) {
                foreach(var type in module.GetTypes().Where(t => t.IsEnum)) {
                    var fields = type.Fields.Where(f => f.IsStatic).Select(f => f.Name.ToUpperInvariant()).ToArray();
                    if(fields.Contains("GRAB") && fields.Contains("WALK"))
                        Console.WriteLine(path+"\t"+type.FullName+"\t"+String.Join(" ",fields));
                }
            }
        }
    }
}
