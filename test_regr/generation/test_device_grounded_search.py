from itertools import product

import pytest
import torch

from domiknows.generation.dfa.core import DFA
from domiknows.generation.dfa.productive import SemanticSearchLimitExceeded
from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import ActionSchema, GroundedAction, Literal, PredicateSchema, Rule, RuleDomain, RuleSet
from domiknows.generation.rule_revision.device_search import DeviceGroundedSearch


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def facts(positive=(), negative=()):
    return FactState(frozenset(positive), frozenset(negative))


@pytest.mark.parametrize("device", DEVICES)
def test_batched_grounded_rules_match_pinned_cpu_resolution(device):
    domain = RuleDomain("aliased-actions", (ActionSchema("move", ("item", "item")),),
                        tuple(PredicateSchema(name, ("item",)) for name in ("ready", "obstructed", "inside")))
    snapshot = RuleSet(domain, 7, (
        Rule("protected", "move", (Literal("ready", (0,)),)),
        Rule("ordinary", "move", (Literal("ready", (1,), False),), revisable=True),
        Rule("arrive", "move", effect=Literal("inside", (0,)), revisable=True, p=25),
        Rule("obstruction", "move", (Literal("obstructed", (1,)),), Literal("inside", (1,), False),
             revisable=True, p=.8),
        Rule("tie-positive", "move", (Literal("ready", (0,)),), Literal("inside", (1,)), revisable=True, p=.8),
    ))
    actions = [GroundedAction("move", args) for args in (("book", "book"), ("book", "box"))]
    engine = DeviceGroundedSearch(snapshot, actions, device=device)
    observations = [("ready", "book"), ("ready", "box"), ("obstructed", "book"), ("obstructed", "box")]
    states = [facts((fact for fact, truth in zip(observations, values) if truth is True),
                    (fact for fact, truth in zip(observations, values) if truth is False))
              for values in product((True, False, None), repeat=len(observations))]
    batch = engine.expand(engine.encode(states))
    applicable, known = batch.applicable.tolist(), batch.applicability_known.tolist()
    planes = [plane.tolist() for plane in (batch.writes.positive, batch.writes.negative, batch.unknown, batch.conflicts)]
    for row, state in enumerate(states):
        for column, action in enumerate(actions):
            assert (applicable[row][column] if known[row][column] else None) is snapshot.applicability(action, state)
            result = snapshot.resolve_effects(action, state)
            assert [frozenset(fact for fact, yes in zip(engine.facts, plane[row][column]) if yes)
                    for plane in planes] == [result.writes.positive, result.writes.negative, result.unknown, result.conflicts]


def reference(snapshot, actions, initial, goal, horizon, grammar):
    """Small CPU enumerator using the existing RuleSet implementation."""
    def visit(state, syntax, left, known):
        values = [state.truth(fact) for fact in goal.positive] + [
            None if (value := state.truth(fact)) is None else not value for fact in goal.negative
        ]
        possible = grammar.is_accepting(syntax) and False not in values
        if possible and known and None not in values:
            return True
        if left:
            for label, action in enumerate(actions):
                target = grammar.step(syntax, label)
                applicable = snapshot.applicability(action, state)
                result = snapshot.resolve_effects(action, state)
                if target is None or target in grammar.dead_states or applicable is False or result.conflicts:
                    continue
                successor = facts(state.positive - result.unknown, state.negative - result.unknown)
                successor = successor.update(result.writes.positive, result.writes.negative)
                reached = visit(successor, target, left - 1, known and applicable is True)
                if reached is True:
                    return True
                possible |= reached is None
        return None if possible else False

    return visit(initial, grammar.start_state, horizon, True)


@pytest.mark.parametrize("device", DEVICES)
def test_device_search_matches_cpu_for_eai_and_vlabench_action_bindings(device):
    from test_regr.embodied_rule_revision import joint_revision_domains

    domains = joint_revision_domains()
    for name, opening, placement, relation in (
        ("eai", "open", "putin", "inside"),
        ("vlabench", "open_door", "insert:held", "inside"),
    ):
        domain = domains[name]
        snapshot = RuleSet(domain, 0, domain.initial_rules)
        actions = [GroundedAction(opening, ("fridge",)), GroundedAction(placement, ("book", "fridge"))]
        syntax = DFA(frozenset(range(4)), frozenset({0, 1}), {(0, 0): 1, (1, 1): 2, (0, 1): 3},
                     0, frozenset({2}), frozenset({3}))
        goal = facts([(relation, "book", "fridge")])
        initial = [facts([(predicate, "fridge")]) if predicate else facts() for predicate in ("openable", None)]
        initial.append(facts(negative=[("openable", "fridge")]))
        engine = DeviceGroundedSearch(snapshot, actions, facts=goal.positive, grammar=syntax, device=device)
        for horizon in range(4):
            assert engine.can_reach(initial, [goal] * len(initial), horizon, pair_batch_size=2) == tuple(
                reference(snapshot, actions, state, goal, horizon, syntax) for state in initial
            )
        assert engine.can_reach(initial, [goal] * len(initial), 2) == (True, None, False)
        with pytest.raises(SemanticSearchLimitExceeded):
            engine.can_reach(initial, [goal] * len(initial), 2, max_state_expansions=1)


def test_uncertain_write_does_not_turn_a_possible_goal_into_impossibility():
    item = ("item",)
    domain = RuleDomain("unknown-effect", (ActionSchema("move", item),),
                        (PredicateSchema("ready", item), PredicateSchema("inside", item)))
    snapshot = RuleSet(domain, 1, (Rule("possible-placement", "move", (Literal("ready", (0,)),),
                                       Literal("inside", (0,)), revisable=True),))
    action = GroundedAction("move", ("book",))
    engine = DeviceGroundedSearch(snapshot, [action])
    before = facts(negative=[("inside", "book")])
    assert engine.can_reach([before], [facts([("inside", "book")])], 1) == (None,)
