"""Counterexamples with overlapping names in a single finite grounding."""
from types import SimpleNamespace

from domiknows.embodiedAgent.safety import _programs
from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from ..knowledge.complex_lcs import build_complex_knowledge, complex_event
from ..knowledge.physics_lcs import build_physics_knowledge, physics_event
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
            facts["source_role", q, 0, e] = e == "egg"
            facts["target_role", q, 0, e] = e == "plate"
    event = PredicateEvent(event.domain, facts, variable_domains={"q": (0, 1), "i": (0,), "a": ("place",), "x": entities, "y": entities})
    rule = knowledge._compiled()["enforce"]["complex__destination"]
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


def test_predecessors_are_local_to_each_matched_step():
    program = build_complex_knowledge()._compiled()["enforce"]["complex__predecessor"]
    block = {"roles": {r: (r,) for r in ("hammer", "painting", "nail", "counter")}}
    op = SimpleNamespace(action="pick", subject="painting", destination=None)
    facts = {}
    for q in (0, 1):
        history = ("place", "hammer", "counter") if q == 0 else ("push", "hammer", "nail")
        state = SimpleNamespace(performed={history}, facts=None)
        event = complex_event("hammer_nail_and_hang_picture", block, state, op, context_id=q)
        facts.update(event.values)
        # Match the painting pick to different prerequisites in each request.
        facts["requires_any", q, 3, 2] = q == 0
        facts["requires_any", q, 3, 1] = q == 1
    event = PredicateEvent(event.domain, facts, variable_domains={**event.variable_domains, "q": (0, 1)})
    assert program.check(event)
    facts["requires_any", 0, 3, 1] = True
    assert not program.check(event)
    facts["done__pick", 0, "painting"] = True
    assert program.check(event)


def test_nested_witnesses_do_not_escape_to_outer_dfa_assignments():
    rules = build_complex_knowledge()._compiled()["enforce"]
    for name, free in {"pick": "qx", "destination": "qiy", "history": "qi",
                       "final": "qiec", "predecessor": "qix"}.items():
        rule, = rules["complex__" + name].rules
        assert set(rule.free_variables) == set(free), name
    assert {"j", "v", "w", "y"} <= set(rules["complex__predecessor"].rules[0].variables)
    for name, program in build_poker_knowledge()._compiled()["enforce"].items():
        if name.endswith("__required_cards"):
            assert set(program.rules[0].free_variables) == {"q", "c", "r"}, name


def test_unknown_winning_card_location_is_neither_success_nor_failure():
    knowledge = build_poker_knowledge()
    _, cards, required = CASES[0]
    event = poker_event(selection(cards), state(5, required))
    name = "poker__required_cards"

    def verdict():
        (_, observation), = knowledge.relay(event, {name})
        return observation.truth

    assert verdict() is True
    fact = next(k for k in event.values if k[0] == "location_known")
    event.values[fact] = False
    event.values[("at_destination", *fact[1:])] = False
    assert verdict() is None
    event.values[fact] = True
    assert verdict() is False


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


def test_rank_uses_comparison_facts_without_reselecting_the_button():
    rule = build_physics_knowledge()._compiled()["enforce"]["physics__rank"]
    event = physics_event("density_qa", {"candidates": ("a", "b", "c"), "phrases": ("medium",)}, "b")
    event.values["greater", "request", "a", "b"] = True
    assert rule.check(event)
    event.values["greater", "request", "c", "b"] = True
    assert not rule.check(event)


def test_poker_policy_is_joined_by_the_compiled_rule():
    knowledge = build_poker_knowledge()
    _, cards, pair = CASES[8]
    event = knowledge.classify(poker_event(selection(cards), state(5, pair)))
    rule = knowledge._compiled()["enforce"]["poker__required_cards"]
    assert rule.check(event)
    # Requiring the kickers as well must change the verdict on the same deal.
    event.values["requires_member", 2] = True
    assert not rule.check(event)


def test_evidence_known_and_holds_use_the_same_row():
    rules = build_research_knowledge()._compiled()["enforce"]
    facts = {(kind, r): kind == row for r, row in enumerate(("spatial", "temporal", "geometry"))
             for kind in ("spatial", "temporal", "geometry")}
    for r in range(3):
        facts["known", r] = facts["holds", r] = r != 1
    event = PredicateEvent("research", facts, variable_domains={"r": (0, 1, 2)})
    assert not rules["research__evidence_known"].check(event)
    assert rules["research__evidence_holds"].check(event)
    facts["known", 1] = True
    assert rules["research__evidence_known"].check(event)
    assert not rules["research__evidence_holds"].check(event)


def test_skill_and_destination_guards_are_compiled_joins():
    rule = build_complex_knowledge()._compiled()["enforce"]["complex__destination"]
    block = {"roles": {"reagent": ("salt",), "flask": ("jar",), "table": ("desk",)}}
    op = SimpleNamespace(action="place", subject="salt", destination="desk")
    event = complex_event("take_chemistry_experiment", block, None, op)
    assert rule.check(event)
    # Rebind only the operation. Pouring the same reagent onto the desk fails.
    event.values["action", "request", "place"] = False
    event.values["action", "request", "pour"] = True
    assert not rule.check(event)


def test_same_reagent_and_exact_repeat_are_checked_in_the_lc():
    rule = build_complex_knowledge()._compiled()["enforce"]["complex__predecessor"]
    block = {"roles": {"reagent": ("a", "b"), "flask": ("f",), "table": ("t", "u")}}
    state = SimpleNamespace(performed={("pour", "b", "f"), ("place", "a", "u")})
    op = SimpleNamespace(action="place", subject="a", destination="t")
    event = complex_event("take_chemistry_experiment", block, state, op)
    assert not rule.check(event)
    event.values["performed", "request", 0, "a", "f"] = True
    assert rule.check(event)
    event.values["performed", "request", 0, "a", "f"] = False
    event.values["performed", "request", 1, "a", "t"] = True
    assert rule.check(event)


def test_articulation_polarity_is_part_of_the_formula():
    from ..articulation import KINDS, build_articulation_knowledge
    rule = build_articulation_knowledge()._compiled()["enforce"]["articulation__required_goal"]
    facts = {(kind, 0): kind == "book_outside" for kind in KINDS}
    facts.update({("known", 0): True, ("observed", 0): True, ("desired", 0): False})
    event = PredicateEvent("articulation", facts, "completion", variable_domains={"r": (0,)})
    assert not rule.check(event)
    facts["desired", 0] = True
    assert rule.check(event)
