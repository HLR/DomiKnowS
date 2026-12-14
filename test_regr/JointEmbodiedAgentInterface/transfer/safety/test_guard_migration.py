"""The guard reaches the audit's verdict on every rule, for every combination of evidence."""

import random
from itertools import product

import pytest

from .guard_bindings import decide
from .physical_execution import frame_decision
from .rules import MOTION_RULES, RULES, _programs, decision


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


def motion_rules_with_predicates():
    programs = _programs()
    for rule in MOTION_RULES:
        compiled = programs[rule].rules[0]
        yield rule, tuple(sorted(compiled.predicates)), tuple(compiled.variables)


@pytest.mark.parametrize("rule,predicates,variables", list(motion_rules_with_predicates()),
                         ids=[rule for rule, _, _ in motion_rules_with_predicates()])
def test_a_replayed_frame_reaches_the_same_verdict_as_the_replay_reached_alone(rule, predicates,
                                                                               variables):
    """The replay harness decided these rules itself; through the guard it must not differ.

    Every combination, not a sample: a motion rule has few enough predicates to settle the
    question by exhaustion rather than by trusting a seed.
    """
    grounding = {name: f"entity_{name}" for name in variables}
    grounding["step"] = 0
    for values in product((True, False, None), repeat=len(predicates)):
        facts = dict(zip(predicates, values))
        assert frame_decision(rule, grounding, facts, state="state", source="measured") == \
            decision(rule, grounding, facts), (rule, facts)


def test_a_replayed_reading_must_name_the_state_it_was_read_at():
    """A replay used to decide motion without naming an instant, so staleness went unchecked."""
    grounding = {"step": 0, "frame": (0, "before")}
    with pytest.raises(ValueError, match="bind 'contact_forces_ok' to the state"):
        frame_decision("force_within_limits", grounding,
                       {"motion_frame": True, "contact_forces_ok": True},
                       state=None, source="measured")
