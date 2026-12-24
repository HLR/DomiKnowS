"""Counterexamples with overlapping names in a single finite grounding."""
from types import SimpleNamespace

from domiknows.embodiedAgent.safety import _programs
from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from ..knowledge.complex_lcs import build_complex_knowledge, complex_event
from ..knowledge.physics_lcs import build_physics_knowledge
from ..knowledge.poker_lcs import build_poker_knowledge, poker_event
from ..knowledge.research_lcs import build_research_knowledge
from ..official.selection_graph import build_selection_graph
from .test_poker_knowledge import CASES, selection, state


def test_rank_counts_only_members_of_the_chosen_request():
    program = build_selection_graph("two_requests").program
    tags = ("a", "b")
    facts = {}
    for q, first in enumerate(tags):
        for rank in range(1, 9):
            facts[f"rank_{rank}", q] = rank == 1
        facts["property_requested", q] = False
        for s in tags:
            facts["chosen", q, s] = s == first
            facts["shows_property", q, s] = False
            facts["member", q, s] = True
            for o in tags:
                facts["precedes", q, o, s] = o == first and o != s
    event = PredicateEvent("selection", facts, variable_domains={"q": (0, 1), "s": tags, "o": tags})
    assert program.check(event)
    facts["precedes", 1, "a", "b"] = True
    assert not program.check(event)


def test_destination_joins_subject_and_receiver_of_the_same_operation():
    knowledge = build_complex_knowledge()
    block = {"roles": {"ingredient": ("egg",), "plate": ("plate",)}}
    entities = ("egg", "plate", "cup")
    facts = {}
    for q, (x, y) in enumerate((("egg", "plate"), ("cup", "egg"))):
        op = SimpleNamespace(action="place", subject=x, destination=y)
        event = complex_event("cook_dishes", block, None, op, context_id=q)
        facts.update(event.values)
        for e in entities:
            facts["subject_of", q, e] = e == x
            facts["destination_of", q, e] = e == y
            facts["role__ingredient", q, e] = e == "egg"
            facts["role__plate", q, e] = e == "plate"
    event = PredicateEvent(event.domain, facts, variable_domains={"q": (0, 1), "x": entities, "y": entities})
    rule = knowledge._compiled()["enforce"]["complex__cook__destination"]
    assert rule.check(event)
    facts["destination_of", 0, "plate"] = False
    facts["destination_of", 0, "cup"] = True
    assert not rule.check(event)


def test_threshold_does_not_apply_to_a_different_question():
    rule = build_physics_knowledge()._compiled()["enforce"]["physics__threshold__below"]
    facts = {}
    for q in (0, 1):
        facts["wants_below", q] = facts["known", q, "s"] = facts["selected", q, "s"] = True
        for t in (0, 1):
            facts["threshold_for", q, t] = facts["greater", q, t, "s"] = t == q
    event = PredicateEvent("physics_selection", facts, variable_domains={"q": (0, 1), "s": ("s",), "t": (0, 1)})
    assert rule.check(event)
    facts["greater", 1, 1, "s"] = False
    assert not rule.check(event)


def test_cards_with_the_same_ids_have_request_specific_obligations():
    knowledge = build_poker_knowledge()
    events = [poker_event(selection(cards), state(5, required), context_id=q)
              for q, (_, cards, required) in enumerate((CASES[0], CASES[-1]))]
    a, b = events
    facts = {**a.values, **b.values}
    event = PredicateEvent(a.domain, facts, "completion", variable_domains={**a.variable_domains, "q": (0, 1)})
    assert all(obs.truth is True for _, obs in knowledge.relay(event))
    facts["at_destination", 0, "card0"] = False
    assert any(obs.truth is False for _, obs in knowledge.relay(event))


def test_joint_witness_must_belong_to_the_requirement_row():
    rule = build_research_knowledge()._compiled()["enforce"]["research__grounding_joint"]
    facts = {}
    for r in (0, 1):
        facts["grounding", r] = facts["joint", r] = True
        for h in (0, 1):
            facts["hypothesis", r, h] = r == h
            facts["alive", r, h] = facts["compatible", r, h] = True
    event = PredicateEvent("research", facts, variable_domains={"r": (0, 1), "h": (0, 1)})
    assert rule.check(event)
    facts["compatible", 1, 1] = False
    assert not rule.check(event)


def test_sweep_evidence_is_specific_to_step_and_skill():
    rule = _programs()["necessary_sweep_clear"]
    facts = {}
    for step in (0, 1):
        for skill in ("open", "close"):
            facts["articulates", step, skill, "door"] = (step == 0) == (skill == "open")
            facts["fixture_sweep_clear", step, skill, "door"] = True
    event = PredicateEvent("safety", facts, variable_domains={
        "step": (0, 1), "skill": ("open", "close"), "target": ("door",)})
    assert rule.check(event)
    facts["fixture_sweep_clear", 1, "close", "door"] = False
    assert not rule.check(event)
