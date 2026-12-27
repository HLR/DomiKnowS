"""Independently expand the nine generated VLABench schemas in the review."""
import json
from pathlib import Path
from itertools import product

root=Path(__file__).parent
trees=json.loads((root/"programs.json").read_text())["vla task"]
index=json.loads((root/"inventory.json").read_text())
skills="close_door insert lift open_door open_laptop pick place pour press pull push".split()

def evaluate(t, values):
    op,*args=t
    if op=="predicate":
        assert args[1]==["op"]
        return args[0] in values
    if op=="count":
        assert args[0]=="exactL"
        return sum(evaluate(expr,values) for local,expr in args[2])==args[1]
    result=[evaluate(expr,values) for expr in args]
    if op=="andL":return all(result)
    if op=="orL":return any(result)
    if op=="ifL":return not result[0] or result[1]
    assert op=="notL"
    return not result[0]

counts={}
def check(n,values,expected):
    key=index[f"vla{n}"][0]
    assert evaluate(trees[key],values)==expected,(n,values,expected)
    counts[n]=counts.get(n,0)+1

def flags(names):
    for bits in product((False,True),repeat=len(names)):
        yield {n for n,b in zip(names,bits) if b}

for selected in flags(["skill:"+s for s in skills]):
    check(70,selected|{"operation"},len(selected)==1)
    check(70,selected,True)

for s in skills:
    for values in flags(["has_target_entity","has_target_container","fact:entity_value_usable",
                         "fact:container_value_usable","fact:has_undeclared_argument","fact:subject_equals_destination"]):
        values.update(("operation","skill:"+s))
        ent="has_target_entity" in values
        dest="has_target_container" in values
        valid=(ent==(s in ("pick","press","open_laptop","close_door","open_door"))
               and (s=="push" or dest==(s in ("pour","place","insert")))
               and (not ent or "fact:entity_value_usable" in values)
               and (not dest or "fact:container_value_usable" in values)
               and "fact:has_undeclared_argument" not in values)
        check(71,values,valid)
        check(73,values,not(dest and (ent or s in ("place","pour","insert","push"))
                            and "fact:subject_equals_destination" in values))
    for other in skills:
        for f in flags(["at_skill_choice","explicit_sequence","default:sequence","is_final",
                        "request:minimum_complete","request:required_skills_supported"]):
            vals=f|{"operation","skill:"+s,"request:sequence_skill:"+s,"request:cycle_skill:"+other,
                    "default:skill:"+other,"request:required_skill:"+s,"history:"+other,"default:required:"+s}
            check(85,vals,"at_skill_choice" not in f or s==other)
            check(88,vals,"is_final" not in f or (s==other and "request:minimum_complete" in f
                                                 and "request:required_skills_supported" in f))
            check(89,vals,"at_skill_choice" not in f or "explicit_sequence" in f or "default:sequence" not in f or s==other)
            check(92,vals,"is_final" not in f or s==other)

for idx, length, minimum in product(range(6),range(1,4),range(2,5)):
    for f in flags(["explicit_sequence","default:sequence","is_final"]):
        vals=f|{f"default:length:{length}",f"default:minimum:{minimum}"}|{f"position>={k}" for k in range(1,idx+1)}
        check(90,vals,"is_final" not in f or "default:sequence" not in f or "explicit_sequence" in f or idx==length-1)
        check(91,vals,"is_final" not in f or idx>=minimum-1)
print(counts,sum(counts.values()))
(root/"expanded.json").write_text(json.dumps(counts,indent=2))
