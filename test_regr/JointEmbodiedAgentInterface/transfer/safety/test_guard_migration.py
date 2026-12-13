"""The guard reaches the audit's verdict on every rule, for every combination of evidence."""

import random
from itertools import product

import pytest

from .guard_bindings import decide
from .rules import RULES, _programs, decision


def rules_with_predicates():
    programs = _programs()
    for rule in RULES:
        if rule in programs:
            compiled = programs[rule].rules[0]
            yield rule, tuple(sorted(compiled.predicates)), tuple(compiled.variables)


def assignments(predicates, *, limit=400, seed=0):
    """Every way the audit could have observed these predicates, or a sample of them."""
    if len(predicates) <= 6:
        return [dict(zip(predicates, values))
                for values in product((True, False, None), repeat=len(predicates))]
    rng = random.Random(seed)
    return [{name: rng.choice((True, False, None)) for name in predicates} for _ in range(limit)]


@pytest.mark.parametrize("rule,predicates,variables", list(rules_with_predicates()),
                         ids=[rule for rule, _, _ in rules_with_predicates()])
@pytest.mark.parametrize("required_now", [False, True])
def test_the_guard_and_the_audit_agree_on_every_evidence_combination(rule, predicates, variables,
                                                                     required_now):
    grounding = {name: f"entity_{name}" for name in variables}
    grounding["step"] = 0
    instant = ("scene", "prefix")
    for facts in assignments(predicates):
        supplied = {name: value for name, value in facts.items() if value is not None}
        expected = decision(rule, grounding, supplied, required_now=required_now)
        assert decide(rule, grounding, supplied, required_now=required_now,
                      state=instant) == expected, (rule, supplied)


@pytest.mark.parametrize("facts,message", [
    ({"not_a_predicate": True}, "unexpected facts"),
    ({"pours": "yes"}, "must be Boolean"),
])
def test_the_guard_refuses_the_bindings_the_audit_refused(facts, message):
    grounding = {"step": 0, "source": "a", "destination": "b"}
    with pytest.raises(ValueError, match=message):
        decide("pour_setup_ready", grounding, facts, state=("scene", "prefix"))


def test_a_missing_variable_is_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="missing variables"):
        decide("pour_setup_ready", {"step": 0}, {"pours": True}, state=("scene", "prefix"))


def test_a_reading_without_an_instant_is_refused_rather_than_bound_to_the_step():
    """A state monitor exists to say when it looked; nothing else may stand in for that."""
    grounding = {"step": 0, "destination": "cup"}
    with pytest.raises(ValueError, match="bind 'receiver_open' to the state"):
        decide("destination_accessible", grounding, {"transfers_into": True, "receiver_open": True})
