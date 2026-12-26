"""Independent finite truth tables. Python predicates below are test oracles only."""
import json
from itertools import product
from pathlib import Path

from domiknows.embodiedAgent.obligations import ablate, holds

results = {}


def check(rule, names, expected, permission=False):
    fields = names.split()
    count = changes = 0
    for bits in product((False, True), repeat=len(fields)):
        facts = dict(zip(fields, bits))
        oracle = expected(*bits)
        before = holds(rule, **facts)
        with ablate(rule):
            disabled = holds(rule, **facts)
        after = holds(rule, **facts)
        assert before == after == oracle and disabled == permission, (rule, facts, oracle, before, disabled, after)
        changes += before != disabled
        count += 1
    assert changes
    results[rule] = dict(rows=count, changed=changes)


check("contact_action", "touch switch_off declared switch_on", lambda *v: any(v))
check("effective_write", "overwritten declared", lambda later, declared: False if later else declared)
check("interval_covered", "declared projected start_observed bounded end_observed",
      lambda declared, projected, start, bounded, end: declared and projected and start and (end if bounded else True))
check("authorized_resume", "authorized owns skip root", lambda *v: all(v))
check("resume_binding", "hand object first", lambda h, o, first: (h and o) if first else True, True)
check("interval_window", "bounded started before_end", lambda b, s, end: s and (end if b else True))
check("position_proof", "resource position prefix", lambda *v: all(v))
check("interval_member", "identity window", lambda *v: all(v))
check("advance_witness", "prefix proof negative same_time match minimum_reached",
      lambda valid, proof, neg, same, matched, enough: valid and proof and (same if neg else matched and enough))
check("signed_witness", "present absent negative", lambda p, a, n: a if n else p)
check("count_proven", "upper lower", lambda *v: all(v))
check("part_evidence", "linked property exists", lambda *v: all(v))
check("transfer_guard", "prohibited transfer", lambda blocked, active: not blocked if active else True, True)
check("expansion_proof", "effects agreement declared_steps", lambda *v: all(v))
# Exhaustively compare both ownership branches with the preceding release and resource equations.
check("resource_allowed", "required proven strict known",
      lambda required, proof, strict, known: not required or proof or (not strict and not known), True)
check("release_allowed", "release known matches other_holds receipt empty",
      lambda release, known, matches, other, receipt, empty:
      not release or (not other and (not known or matches or (empty and receipt))), True)

print(len(results), "tables", sum(x["rows"] for x in results.values()), "rows",
      sum(x["changed"] for x in results.values()), "changed and restored")
Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2))

