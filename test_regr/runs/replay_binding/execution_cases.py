"""Independent finite truth tables for examples 50-61. No training or reference labels."""
from collections import Counter
import itertools
from pathlib import Path
import json

from domiknows.embodiedAgent.execution_lcs import (
    eligible, requirements, monitor_check, target_match, prefix_obligations, execution_step,
)
from domiknows.embodiedAgent.obligations import holds, ablate
from domiknows.generation.grounded_facts import RequirementObservation

counts = Counter()
switches = Counter()


def check(n, actual, expected):
    assert actual == expected, (n, actual, expected)
    counts[n] += 1


def table(n, name, fields, oracle, *, permission=False):
    for bits in itertools.product((False, True), repeat=len(fields.split())):
        row = dict(zip(fields.split(), bits))
        result = holds(name, **row)
        check(n, result, oracle(*bits))
        with ablate(name):
            disabled = holds(name, **row)
            assert disabled == permission, (n, name, row)
            switches[name] += int(result != disabled)
        assert holds(name, **row) == result


table(50, "eligible_entity", "listed instance indexed", lambda l,i,c: l or (i and c))
table(51, "part_exists", "parent_known decomposed part_known", lambda a,b,c: a and b and c)
table(51, "part_property", "aggregate both_parts direct", lambda a,b,c: b if a else c)
table(52, "capability", "grasp opening closing pour graspable openable closeable pourable",
      lambda *xs: any(a and b for a,b in zip(xs[:4], xs[4:])))
table(52, "needs_hand", "placement release_action carry push targeted",
      lambda a,b,c,d,e: a or b or c or (d and e))
table(52, "needs_container", "inside visual pour", lambda a,b,c: a or (b and c))
table(52, "needs_open", "inside_required placement enclosed", lambda a,b,c: a or (b and c))
table(53, "hand_consistent", "assigned denied known observed same",
      lambda a,b,c,d,e: not (a and b) and (not c or not d or e), permission=True)
table(53, "exclude_holder", "known same", lambda a,b: a and not b)
table(54, "propagate", "linked relation_allowed bound", lambda a,b,c: a and b and c)
table(54, "invalidate_location", "owner grasp places changed", lambda a,b,c,d: a and (b or (c and d)))
table(55, "expanded_step", "schema pointer check_distinct self_transfer fixture repeated wrong_target inaccessible",
      lambda a,b,c,d,*rest: a and b and not (c and d) and not any(rest), permission=True)
table(55, "expansion_agrees", "declared known same", lambda a,b,c: not a or (b and c), permission=True)
table(56, "historical_position", "specified sequence_match cyclic cycle_match",
      lambda a,b,c,d: (not a or b) and (not c or d), permission=True)
table(57, "outstanding", "grasp prior release", lambda a,b,c: a or (b and not c))
table(57, "owns_role", "active_hand occupied requested same", lambda a,b,c,d: a and b and (not c or d))
table(58, "ordered_witness", "present first later", lambda a,b,c: a and (b or c))
table(58, "witness_group", "conjunction all_found any_found", lambda a,b,c: b if a else c)
table(59, "criterion_proof", "criterion complete", lambda a,b: a and b)
table(60, "role_match", "explicit valid same held held_matches", lambda a,b,c,d,e: (b and c) if a else (d and e))
table(60, "target_guard", "first requested matches", lambda a,b,c: not a or not b or c, permission=True)
table(61, "execution_valid", "previous_valid step_valid", lambda a,b: a and b)
table(61, "successful_plan", "execution goal", lambda a,b: a and b)

for length in range(5):
    for values in itertools.product((True, False, None), repeat=length):
        expected = False if False in values else True if values and all(values) else None
        check(59, monitor_check("goal_completion", [RequirementObservation(str(i), x)
                                                   for i,x in enumerate(values)]).satisfied, expected)
    for seq in itertools.product(("pick", "place", "insert", "press"), repeat=length):
        relevant = [x for x in seq if x != "press"]
        for hand, cycle in itertools.product(("left", "right", None), ((), ("pick", "place"))):
            expected = not cycle or seq == (cycle * length)[:length]
            if relevant and relevant[-1] == "pick":
                expected &= hand == "right"
            try:
                prefix_obligations(seq, None, cycle, ((hand,"cup"),) if hand else ())
                actual = True
            except ValueError:
                actual = False
            check(57 if not cycle else 56, actual, expected)

assert len(switches) == 23 and min(switches.values()) > 0
print(sum(counts.values()), counts, len(switches), sum(switches.values()))
Path(__file__).with_suffix(".json").write_text(json.dumps(dict(cases=counts, changed=switches), indent=2))
