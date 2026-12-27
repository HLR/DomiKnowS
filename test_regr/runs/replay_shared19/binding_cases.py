"""Independent finite oracles and isolated rule removals for examples 62-73."""
from collections import Counter
import itertools
from pathlib import Path
import json

from domiknows.embodiedAgent.binding_lcs import (
    atom_evidence, occurrence, destination, history_complete, known_milestones,
)
from domiknows.embodiedAgent.obligations import ablate, holds
from domiknows.embodiedAgent.execution_lcs import hand_evidence

counts = Counter()
switches = Counter()


def check(number, actual, expected):
    assert actual == expected, (number, actual, expected)
    counts[number] += 1


def table(number, name, fields, oracle, permission=False):
    for bits in itertools.product((False, True), repeat=len(fields.split())):
        facts = dict(zip(fields.split(), bits))
        result = holds(name, **facts)
        check(number, result, oracle(*bits))
        with ablate(name):
            disabled = holds(name, **facts)
            assert disabled == permission
            switches[name] += int(disabled != result)
        assert holds(name, **facts) == result


table(62,"occurs","in_scope matches", lambda a,b: a and b)
table(62,"absent","complete occurred", lambda a,b: a and not b)
table(63,"known_atom","positive negative closed_world", lambda a,b,c: a or b or c)
table(63,"negative_atom","positive negative closed_world", lambda a,b,c: not a and (b or c))
table(63,"known_result","decisive fully_known", lambda a,b: a or b)
table(64,"scope","inside_interval event_scope final", lambda a,b,c: a and (b or c))
table(65,"binding_ready","requires_subject occupied bound", lambda a,b,c: not a or not b or c,True)
table(66,"unique_owner","candidate competitor", lambda a,b: a and not b)
table(67,"preferred_destination","available more_specific", lambda a,b: a and not b)
table(68,"cycle_free","reachable same", lambda a,b: not (a and b), True)
table(68,"path","direct first_leg second_leg", lambda a,b,c: a or (b and c))
table(69,"continuation_root","pending needs_hand optional_target", lambda a,b,c: a and (b or c))
table(70,"spatial_match","direct symmetric reverse", lambda a,b,c: a or (b and c))
table(70,"alias_match","identical component belongs", lambda a,b,c: a or (b and c))
table(71,"self_transfer","destination same placement push named", lambda a,b,c,d,e: a and b and (c or d or e))
table(71,"fixture_pick","pick named static", lambda a,b,c: a and b and c)
table(71,"repeat_pick","pick named visited reusable", lambda a,b,c,d: a and b and c and not d)
table(71,"wrong_destination","destination expected matches", lambda a,b,c: a and b and not c)
table(71,"blocked_container","placement destination enclosed opened supplied denied closed",
      lambda a,b,c,d,e,f,g: a and b and c and not d and (not e or f or g))
table(72,"history_complete","length_met all_seen", lambda a,b: a and b)
table(72,"schema_complete","specified waiver history_met", lambda a,b,c: not a or b or c)
table(72,"sequence_done","pending_sequence override goal_bound", lambda a,b,c: not a or (b and not c))
table(72,"pending_request","answer patterns", lambda a,b: a or b)
table(73,"commit_step","binding_valid derivation_active", lambda a,b: a and b)

for length in range(6):
    for events in itertools.product((False, True), repeat=length):
        for start in range(length+1):
            for end in range(start, length+1):
                matches = ((start <= i < end, value) for i,value in enumerate(events))
                found = any(events[start:end])
                check(62, occurrence(matches), (found, not found))

for a,b,c in itertools.product((None,"x","y"), repeat=3):
    check(67, destination(a,b,c), a or b or c)
for value, closed in itertools.product((True,False,None),(True,False)):
    check(63, atom_evidence(value is True,value is False,closed), False if closed and value is None else value)

for length in range(1,4):
    for seq in itertools.product(("a","b","c"),repeat=length):
        facts = [("held","right",obj) for obj in seq]
        with ablate("hand_consistent"):
            winners, yes, no = hand_evidence({},facts,set(),lambda h,x: ("held",h,x))
            check(66, winners, {"right":seq[0]} if len(set(seq)) == 1 else {})

nodes = ("a","b","c")
edges = list(itertools.permutations(nodes,2))
for mask in range(1 << len(edges)):
    selected = [edge for i,edge in enumerate(edges) if mask & (1 << i)]
    milestones = [(n,n,None,None,tuple(y for x,y in selected if x==n),True) for n in nodes]
    acyclic = any(all(order.index(y) < order.index(x) for x,y in selected)
                  for order in itertools.permutations(nodes))
    for bits in range(8):
        completed = {n for i,n in enumerate(nodes) if bits & (1 << i)}
        for disabled in (False,True):
            with ablate(*(("predecessors",) if disabled else ())):
                try:
                    known_milestones(milestones,completed)
                    valid = True
                except ValueError:
                    valid = False
                expected = acyclic and (disabled or all(y in completed for x,y in selected if x in completed))
                check(68, valid, expected)
assert len(switches)==24 and min(switches.values())>0
print(sum(counts.values()), counts, len(switches), sum(switches.values()))
Path(__file__).with_suffix(".json").write_text(json.dumps(dict(cases=counts, changed=switches), indent=2))
