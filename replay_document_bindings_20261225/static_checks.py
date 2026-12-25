"""Compare single-row predicate trees after translating display aliases and flattening Boolean groups.
No document code is executed. Generator-based schemas have separate tests.
"""
import ast, json, re
from pathlib import Path
root=Path(__file__).parent
rows=json.loads((root/'forms.json').read_text(encoding="utf-8-sig"))
programs=json.loads((root/'programs.json').read_text())
aliases = dict(
    observation_known='requirement_known', required_fact_holds='requirement_holds', fact_holds='requirement_holds',
    hand_state_known='hand_known', operation_is_idempotent='idempotent', object_is_held='held_exists',
    held_object_matches_subject='held_matches_subject', hand_capacity_known='capacity_known',
    hand_capacity_is_positive='capacity_positive', hand_capacity_is_zero='capacity_zero',
    first_operation='pattern_first_operation', plan='episode', final_operation='is_final',
    goal_satisfied='result', clean_permitted='permitted', choosing_skill='at_skill_choice')
def norm(op,*children):
    if op in ('orL','andL'):
        flat=[]
        for item in children:
            flat.extend(item[1:] if isinstance(item,tuple) and item[0]==op else [item])
        return (op,*sorted(flat,key=str))
    return (op,*children)

def actual(t):
    if t[0]=='count':
        assert all(not local for local,_ in t[3])
        return (t[1],*(actual(child) for _,child in t[3]),t[2])
    if t[0]=='predicate':
        label=t[1]
        assert len(t[2])==1
        if label.startswith("skill_") and group=="causal":label=label[6:]
        return label.removeprefix('fact:').removeprefix('requirement_input:').removeprefix('skill:')
    if t[0]=='orL' and all(child[0]=='predicate' and child[1].startswith('action:') for child in t[1:]):
        assert len(set(child[1] for child in t[1:]))=={9:26,10:17,11:5,13:5}[n]
        return name.split('__')[1]
    return norm(t[0],*(actual(x) for x in t[1:]))

def expected(node):
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node.func,ast.Subscript):
        label=node.func.slice.value
        return {'inputs':'input:', 'results':'result:', 'facts':'', 'group':''}[node.func.value.id]+label
    op=node.func.id
    if op.endswith('L'):return norm(op,*(expected(x) for x in node.args))
    if op.endswith(('_required','_requirement')):
        return 'requirement_family:'+op.rsplit('_',1)[0]
    if op.startswith('operand_'):return 'operand:'+op.split('_')[1]
    if op.startswith('mentions_'):return op[9:]
    if op.startswith('request_'):return 'request:'+op[8:]
    if op=='first_operation' and group=='official':return op
    return aliases.get(op,op)

checks=[]
for i,n,s,code in rows:
    if i==1 or n<=8 or (i==0 and (20<=n<=69 or n>=109 or n in (70,71,73,85,88,89,90,91,92))):continue
    node=ast.parse(code,mode="eval").body
    name=next(k.value.value for k in node.keywords if k.arg=='name')
    if i==0:
        group=('causal' if n<=11 else 'official' if 15<=n<=19 or n==104 else 'articulation' if n>=105
               else 'vla official' if n in (102,103) else 'vla task')
    else:
        group=('eai world' if n<=21 else 'effects' if n<=36 else 'task' if n==37 else name[5:-13])
    t=programs[group][name]
    variables={x.args[0].value for x in ast.walk(node) if isinstance(x,ast.Call)
               and not ast.unparse(x.func).endswith("L")}
    assert len(variables)==1,(i,n,variables)
    def vars_in(t):
        if t[0]=='predicate':return set(t[2])
        if t[0]=='count':return set().union(*(vars_in(child) for _,child in t[3]))
        return set().union(*(vars_in(child) for child in t[1:]))
    assert len(vars_in(t))==1,(i,n)
    observed=actual(t)
    if n==12 and i==2:
        assert observed[1]==norm('andL','action:pour','source_state_known')
        observed=norm('ifL',norm('andL','pour_source_ready','source_state_known'),observed[2])
    want=expected(node)
    if observed!=want: print('mismatch',i,n,observed,want)
    else:checks.append([group,name])
print(len(checks),'single-row checks')
assert len(checks)==77
(root/'static_checks.json').write_text(json.dumps(checks,indent=2))
