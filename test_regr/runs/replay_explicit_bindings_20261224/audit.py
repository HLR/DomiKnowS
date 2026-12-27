"""Run as a module from the repository root. Read only the saved formula strings, never execute them."""
import ast, itertools, json, random
from pathlib import Path
from domiknows.generation.dfa.predicate_monitor import PredicateConstraintProgram, PredicateEvent
from domiknows.embodiedAgent.safety import _programs, _preservation_program
from test_regr.VLABenchAgentInterface.knowledge import complex_lcs,physics_lcs,poker_lcs,research_lcs
from test_regr.VLABenchAgentInterface.official.selection_graph import build_selection_graph
root=Path(__file__).parent
docs=json.loads((root/'formulas.json').read_text())
rules={r.name:PredicateConstraintProgram((r,)) for r in build_selection_graph().program.rules}
for f in [complex_lcs.build_complex_knowledge,physics_lcs.build_physics_knowledge,poker_lcs.build_poker_knowledge,research_lcs.build_research_knowledge]:
    rules.update(f()._compiled()['enforce'])
rules.update({p.rules[0].name:p for p in _programs().values()})
rules['grounded__preservation']=_preservation_program()[1]
docs['preservation']='ifL(andL(preservation_required("requirement"),requirement_known("requirement")),requirement_holds("requirement"),name="grounded__preservation")'
def norm(op,args):
 if op in ('andL','orL'):return (op,*sorted(args,key=str))
 return (op,*args)
def actual(t):
 if t[0]=='predicate':return (t[1],*t[2])
 if t[0]=='count':return (t[1],t[2],*(actual(c) for _,c in t[3]))
 return norm(t[0],list(map(actual,t[1:])))
def wanted(x):
 if isinstance(x,ast.Constant):return x.value
 n=x.func.id.removeprefix('poker_')
 if n=='preservation_required':n='requirement_family:preservation'
 n={'hand_for':'candidate','selection_precedes':'precedes','research_hypothesis':'hypothesis','research_different_binding':'different'}.get(n,n)
 a=list(map(wanted,x.args))
 if n in ('atMostL','exactL','existsL'):a.insert(0,x.keywords[0].value.value if x.keywords else 1)
 return norm(n,a)

# Direct interpretation of the saved declarations. Local variable names are
# assigned from the documented role of each count, independently of compiler metadata.
ops={'ifL','andL','orL','notL','exactL','existsL','atMostL'}
def leaves(t):
    if t[0] not in ops:
        yield t
    else:
        for x in t[1:]:
            if isinstance(x,tuple): yield from leaves(x)
def check(t,env):
    op=t[0]
    if op=='andL':return all(check(x,env) for x in t[1:])
    if op=='orL':return any(check(x,env) for x in t[1:])
    if op=='ifL':return not check(t[1],env) or check(t[2],env)
    if op=='notL':return not check(t[1],env)
    if op in ('existsL','exactL','atMostL'):
        local=sorted({v for _,*args in leaves(t[2]) for v in args if v not in env})
        # The nested hammer witness binds w only inside the inner existential.
        if 'v' in local and 'w' in local:local.remove('w')
        count=sum(check(t[2],dict(env,**dict(zip(local,row)))) for row in itertools.product(*(domains[v] for v in local)))
        return count>=1 if op=='existsL' else count==t[1] if op=='exactL' else count<=t[1]
    return values[(op,*(env[v] for v in t[1:]))]
def outer(t):
    if t[0] in ('existsL','exactL','atMostL'):return set()
    if t[0] not in ops:return set(t[1:])
    return set.union(*(outer(x) for x in t[1:]))
rng=random.Random(44)
results={}
for i,s in docs.items():
    x=ast.parse(s,mode='eval').body
    name=x.keywords[0].value.value
    p=rules[name]
    r=p.rules[0]
    t=wanted(x)
    assert t==actual(r.expression),name
    free=sorted(outer(t))
    assert set(free)==set(r.free_variables),name
    domains={v:range(8 if v=='o' else 2) for _,*args in leaves(t) for v in args}
    keys=sorted({(pred,*row) for pred,*args in leaves(t) for row in itertools.product(*(domains[v] for v in args))})
    yes=0
    for j in range(96):
        prob=(0,1,.25,.5,.75,.9)[j%6] if j<6 else rng.uniform(.15,.95)
        values={key:rng.random()<prob for key in keys}
        if j in (2,3) and name.startswith('poker__category_'):
            category=name.split('__')[1]
            for key in keys:
                pred=key[0]
                values[key]=(pred==category if pred.startswith('category_') else
                             j==3 if pred=='at_destination' else pred!='earlier')
        if j in (2,3) and name=='complex__book__order':
            for key in keys:
                pred=key[0]
                values[key]=(key[2]<key[3] if pred=='earlier_year' else
                             j==3 if pred=='done__push' else pred not in ('done__pick','asks_reverse'))
        expected=all(check(t,dict(zip(free,row))) for row in itertools.product(*(domains[v] for v in free)))
        if j in (2,3) and (name.startswith('poker__category_') or name=='complex__book__order'):
            assert expected==(j==3),name
        observed=p.check(PredicateEvent(r.domain,values,r.phase,variable_domains=domains))
        assert observed==expected,(name,j,expected,observed)
        yes+=expected
    results[name]={'accepted':yes,'rejected':96-yes}
    assert 0<yes<96,name
(root/'truth_checks.json').write_text(json.dumps(results,indent=2))
print('Matched',len(results),'rules and',len(results)*96,'evaluations')
print('No negative samples:',[k for k,v in results.items() if not v['rejected']])

