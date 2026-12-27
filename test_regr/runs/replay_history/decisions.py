"""Independent finite truth tables. The formulas under test live in DomiKnowS."""
import itertools
from collections import Counter
import json
from pathlib import Path
from domiknows.embodiedAgent.obligations import holds, resolve, witness_index
from domiknows.generation.grounded_facts import SelectionRequirement, Operation
from domiknows.embodiedAgent.sources import choose_source
from test_regr.EmbodiedAgentInterface.utils.goal_constraints import evaluate_goal_operator

cases=Counter()
def check(key,actual,expected):
    assert actual==expected,(key,actual,expected)
    cases[key]+=1

def bits(n):
    return itertools.product((False,True),repeat=n)

for x,y in bits(2):
    check(28,holds("distinct",transfer=x,same=y),not x or not y)
for pair in itertools.product((None,"a","b","c"),repeat=2):
    for target in ("a","b","c"):
        for pref in bits(3):
            preferred={x for x,v in zip("abc",pref) if v}
            valid=[x for x in pair if x and x!=target]
            best=sorted(valid,key=lambda x:x not in preferred)
            check(29,choose_source(pair,target,preferred),best[0] if best else None)
for a,b,c,d,e,f in bits(6):
    check(30,holds("release_allowed",release=a,other_holds=b,known=c,matches=d,empty=e,receipt=f),
          not a or (not b and (not c or d or (e and f))))
    check(32,holds("matches_step",action=a,any_subject=b,subject=c,any_target=d,target=e,done=f),
          a and (b or c) and (d or e) and not f)
for a,b,c,d,e in bits(5):
    check(31,holds("accessible",contact=a,near=b,adjacent=c,far=d,negative_near=e),
          not a or b or c or not (d or e))
for a,b,c in bits(3):
    check(33,holds("progress",done=a,matched=b,ready=c),a or (b and c))
    check(36,holds("preserved",protected=a,written=b,changed=c),not (a and (b or c)))
for a,b,c,d in bits(4):
    check(35,holds("fresh",enabled=a,positive=b,stale=c,moved=d),not(a and b and (c or d)))
    atom={("open","door")}
    args=[atom if value else set() for value in (a,b,c,d)]
    try:
        actual=resolve(*args)
    except ValueError:
        actual="conflict"
    expected="conflict" if a and b or c and d else tuple(args[2:] if c or d else args[:2])
    check(39,actual,expected)
for a,b in bits(2):
    check(37,holds("signed",positive=a,observed=b),a==b)
    check(38,evaluate_goal_operator("temporal_witness",(a,b)),a and not b)
for times in itertools.product((None,0,1,2),repeat=3):
    valid=[t for t in times if t is not None]
    check(38,witness_index(times),min(valid,default=None))
    check(38,witness_index(times,latest=True),max(valid,default=None))
for scores in itertools.product((None,1,2,3),repeat=3):
    for kind,rank in (("rank",0),("rank",1),("rank",2),("min",None),("max",None),("above",None),("below",None)):
        sel=SelectionRequirement("press",tuple("abc"),tuple(zip("abc",scores)),kind,threshold=2,rank=rank)
        for obj,value in zip("abc",scores):
            expected=None
            if value is not None:
                if kind in ("above","below"):
                    expected=value>2 if kind=="above" else value<2
                else:
                    k={"min":0,"max":2,"rank":rank}[kind]
                    if sum(x is not None and x<value for x in scores)>k or sum(x is not None and x>value for x in scores)>2-k:
                        expected=False
                    elif None not in scores:
                        expected=True
            check(34,sel.check(Operation("press",obj)).satisfied,expected)
print(sum(cases.values()),cases)
Path(__file__).with_suffix(".json").write_text(json.dumps(cases,indent=2))
