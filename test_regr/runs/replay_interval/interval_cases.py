"""Independent finite oracles and restored ablations for examples 74-85."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from domiknows.embodiedAgent.obligations import ablate, holds
from test_regr.EmbodiedAgentInterface.observed_reward import _combine

counts, changes = Counter(), Counter()


def check(number, actual, expected):
    assert actual == expected, (number, actual, expected)
    counts[number] += 1


def table(number, name, fields, oracle, permission=False):
    for bits in product((False, True), repeat=len(fields.split())):
        facts = dict(zip(fields.split(), bits))
        result = holds(name, **facts)
        check(number, result, oracle(*bits))
        with ablate(name):
            disabled = holds(name, **facts)
            assert disabled == permission
            changes[name] += int(disabled != result)
        assert holds(name, **facts) == result


table(74, "suffix_scope", "negative action", lambda a,b: a and b)
table(74, "negative_context", "outer negation", lambda a,b: a != b)
table(75, "possible_truth", "refuted", lambda a: not a)
table(76, "covered", "supplied scope_active occurrence_active identity_active", lambda *x: all(x))
table(77, "count_excluded", "too_many too_few", lambda *x: any(x))
table(78, "domain_member", "restricted typed", lambda a,b: not a or b)
table(79, "event_identity", "action actor hand source target", lambda *x: all(x))
table(80, "event_visible", "committed occurred", lambda *x: all(x))
table(80, "record_role", "visible applicable named", lambda *x: all(x))
table(81, "ordered_event", "visible first later", lambda a,b,c: a and (b or c))
table(81, "count_met", "minimum_met members_met", lambda *x: all(x))
table(82, "valid_requirement", "applicable failed", lambda a,b: not (a and b), True)
table(82, "transition_commit", "attempted admissible", lambda *x: all(x))
table(83, "resume_pick", "occupied starts_pick has_tail", lambda *x: all(x))
table(84, "resource_proven", "known occupied matches idempotent", lambda a,b,c,d: d or (a and b and c))
table(84, "resource_allowed", "required proven strict known", lambda a,b,c,d: not a or b or not (c or d), True)
table(85, "reset_history", "visible boundary", lambda *x: all(x))

# Enumerate all total completions independently of the bound-based implementation.
for n in range(6):
    for row in product((False, True, None), repeat=n):
        totals = {sum(values) for values in product(*[(False, True) if x is None else (x,) for x in row])}
        for target in range(n + 2):
            expected = False if target not in totals else True if len(totals) == 1 else None
            check(77, _combine("forn", row, target), expected)
        for op, oracle in (("and", lambda x: x == n), ("or", lambda x: x > 0)):
            truths = {oracle(t) for t in totals}
            check(75, _combine(op, row), truths.pop() if len(truths) == 1 else None)
assert len(changes) == 17 and min(changes.values()) > 0
print(sum(counts.values()), counts, len(changes), sum(changes.values()))
Path(__file__).with_suffix(".json").write_text(json.dumps(dict(cases=counts, changed=changes), indent=2))
