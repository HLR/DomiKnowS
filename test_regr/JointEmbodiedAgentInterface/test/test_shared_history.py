"""Counterexamples for the shared execution/history declarations."""
import pytest

from domiknows.embodiedAgent.history import (
    Witness, advance_patterns, can_finish, choose_hand, history_set, proven,
    receipts, role, sequence_allowed, signed_closure,
)
from domiknows.embodiedAgent.obligations import ablate, holds, resolve
from domiknows.generation.grounded_facts import GroundedState, Operation, PlanningFacts, combined
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import (
    ENTITIES, EAIExecutor, build_eai_world_graph, policy_for, encode,
)
from test_regr.EmbodiedAgentInterface.utils.goal_constraints import evaluate_goal_operator
from test_regr.VLABenchAgentInterface.test.test_causal_knowledge_level import (
    compile_policy, op, verified, encode as venc, ENTITIES as VE, build_vlabench_world_graph,
)


@pytest.mark.parametrize("side", ["left", "right"])
def test_explicit_source_controls_both_action_and_effect(side):
    world = build_eai_world_graph("test_identity_" + side, include_default_constraints=True)
    other = "left" if side == "right" else "right"
    facts = {"initial_state": {"held": {side: "apple", other: "cup"},
                               "positive": [["pourable", "cup"], ["pourable", "apple"]]}}
    for predicate in ("POUR", "INSIDE"):
        for source in ("apple", "cup"):
            dfa, vocab = policy_for(world, facts, tl_goal=f"{predicate}({source}, bowl)",
                                    vh_sources={0: ("pour", "apple", "bowl")})
            assert dfa.accepts(encode(vocab, ("pour", "bowl"))) == (source == "apple")


def test_preference_has_no_fallback_effect():
    facts = {"initial_state": {"held": {"right": "cup", "left": None}},
             "entity_properties": {"cup": {"pourable": True}}}
    for disabled in ((), ("preferred",), ()):
        with ablate(*disabled):
            world = build_eai_world_graph("history_source", include_default_constraints=True)
            dfa, vocab = policy_for(world, facts)
            executor = EAIExecutor(world, {"planning_facts": facts}, ENTITIES)
            initial = executor.planning.initial
            state, _, _, action = executor.advance(initial, "pour", ("bowl",), include_operation=True)
            assert dfa.accepts(encode(vocab, ("pour", "bowl"))) == (not disabled)
            assert action.subject == (None if disabled else "cup")
            assert (("inside", "cup", "bowl") in state.facts.positive) == (not disabled)
            if disabled:
                assert state == initial


def test_distinct_activation_reaches_causal_decoder():
    for disabled in ((), ("distinct",), ()):
        with ablate(*disabled):
            world = build_vlabench_world_graph("history_distinct", knowledge_level="causal")
            vocab, grammar, decoder = compile_policy(world, VE, operations=4)
            plan = [op("pick", 0), op("place", 0)]
            seq = venc(plan, vocab, world, VE)
            assert verified(plan, VE, world) == bool(disabled)
            assert grammar.accepts(seq)
            assert decoder.accepts(seq) == bool(disabled)


def test_temporal_and_conflict_activation():
    atom = {("open", "box")}
    assert evaluate_goal_operator("temporal_witness", (True, False))
    assert not evaluate_goal_operator("temporal_witness", (True, True))
    with pytest.raises(ValueError):
        PlanningFacts().evaluate(GroundedState(), Operation("open", "box"), positive=atom, negative=atom)
    with ablate("consistent", "witness"):
        assert not evaluate_goal_operator("temporal_witness", (True, False))
        assert resolve(atom, atom) == (set(), set())
        state, _ = PlanningFacts().evaluate(GroundedState(), Operation("open", "box"),
                                            positive=atom, negative=atom)
        assert not atom.intersection(state.facts.positive | state.facts.negative)


def test_receipt_identity_and_history():
    before = GroundedState(holdings=(("left", "apple"),))
    after = GroundedState(holdings=(("left", None),))
    place = Operation("putin", "apple", "box", hand="left", release=True, relation="inside")
    event = Witness.from_operation(place, ("box",))
    assert event.matches("putin", ("apple", "box"))
    assert not event.matches("putin", ("cup", "box"))
    old = receipts((), before, after, place, event.args)
    assert old == {(("left", "putin", ("box",)), "apple")}
    for hand, obj in (("right", "apple"), ("left", "cup")):
        assert not receipts(old, after, before, Operation("grab", obj, hand=hand, grasp=True), (obj,))
    assert history_set({1}, {2}) == {1, 2}
    assert history_set({1}, {2}, reset=True) == {2}
    with ablate("receipt", "action_identity", "history_member"):
        assert not event.matches("putin", ("apple", "box"))
        assert not receipts((), before, after, place, event.args)
        assert not history_set({1}, {2})


def test_roles_and_exclusions():
    assert role(None, "apple") == "apple"
    assert role("cup", "apple") == "cup"
    assert choose_hand({"right": "cup", "left": "apple"}, "apple") == "left"
    assert choose_hand({"right": "cup"}, "apple", grasp=True) == "left"
    facts = {("open", "box")}
    assert signed_closure(facts, set())[1] == {("closed", "box")}
    with ablate("use_left", "implicit_role", "incompatible"):
        assert choose_hand({"left": "apple"}, "apple") == "right"
        assert role(None, "apple") is None
        assert not signed_closure(facts, set())[1]


def test_sequences_and_overlapping_patterns():
    patterns = (("a",), ("a", "b"))
    assert advance_patterns(patterns, ((),), "a") == ((), ("a",))
    assert can_finish(patterns, (("a",),), 1)
    assert not can_finish(patterns, (("a",),), 0)
    assert not sequence_allowed(None, patterns[1], 1)
    assert sequence_allowed(None, patterns[1], 2)
    assert not sequence_allowed(patterns[1], None, 1, "a")
    with ablate("sequence", "prefix", "can_finish"):
        assert not sequence_allowed(None, patterns[1], 2)
        assert not advance_patterns(patterns, ((),), "a")
        assert not can_finish(patterns, (("a",),), 1)


def test_evidence_and_noop():
    assert combined("goal_completion", (True, None, False)).satisfied is False
    for values in ((), (None,), (True, None)):
        unknown = combined("goal_completion", values)
        assert unknown.satisfied is None and not proven(unknown)
    check = combined("goal_completion", (True,))
    args = dict(proven=proven(check), sequence_done=True, history_met=True, length_met=True)
    assert holds("empty_plan", **args, pending=False)
    assert not holds("empty_plan", **args, pending=True)
    assert not holds("continuation", requires_hold=True, held=False)
    with ablate("continuation", "empty_plan", "evidence_true"):
        assert holds("continuation", requires_hold=True, held=False)
        assert not holds("empty_plan", **args, pending=False)
        assert not proven(combined("goal_completion", (True,)))


def test_observed_score_preserves_supplied_command_source():
    from dataclasses import replace
    from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal
    world = build_eai_world_graph("score_identity", include_default_constraints=True)
    facts = frozenset({("holds_lh", "character", "apple"), ("holds_rh", "character", "cup"),
                       ("pourable", "cup"), ("pourable", "apple")})
    for source in ("apple", "cup"):
        goal = replace(explicit_goal(f"POUR({source}, bowl) then INSIDE({source}, bowl)",
                                     ENTITIES, {}, {}), positive=facts)
        for obj in ("apple", "cup", "box"):
            score = score_observed_eai_goal(["pour", "bowl"], goal, world_bundle=world,
                                            vh_sources={0: ("pour", obj, "bowl")})
            assert score["is_success"] == (source == obj)


def test_action_ablation_reaches_eai_goal_history():
    facts = {"initial_state": {"held": {"right": "cup", "left": None},
                               "positive": [["pourable", "cup"]]}}
    for disabled in ((), ("bound_role",), ("action_identity",), ("witness",), ()):
        with ablate(*disabled):
            world = build_eai_world_graph("action_ablation", include_default_constraints=True)
            dfa, vocab = policy_for(world, facts, tl_goal="POUR(cup, bowl) then INSIDE(cup, bowl)",
                                    vh_sources={0: ("pour", "cup", "bowl")})
            assert dfa.accepts(encode(vocab, ("pour", "bowl"))) == (not disabled)
