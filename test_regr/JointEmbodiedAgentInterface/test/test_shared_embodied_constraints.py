"""Cross-compile identical evidence against each standalone and joint graph."""
from itertools import product

import pytest

from domiknows.generation.dfa.predicate_monitor import PredicateConstraintProgram, PredicateEvent
from domiknows.generation.grounded import Check, RequirementObservation, requirement_events
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import compile_world_constraints as compile_eai
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
from test_regr.VLABenchAgentInterface.constraint_compiler import compile_world_constraints as compile_vla
from test_regr.VLABenchAgentInterface.world_graph import build_vlabench_world_graph
from ..world_graph import build_joint_world_graph


@pytest.fixture(scope="module")
def worlds():
    joint = build_joint_world_graph("shared_test_joint")
    eai = build_eai_world_graph("shared_test_eai", include_default_constraints=True)
    vla = build_vlabench_world_graph("shared_test_vla")
    return [(world, {r.name: PredicateConstraintProgram((r,)) for r in compile_world(world).rules})
            for compile_world, world in ((compile_eai, eai), (compile_eai, joint.eai),
                                         (compile_vla, vla), (compile_vla, joint.vlabench))]


def events(world, family, *observations):
    check = Check(family, True, True, requirements=observations)
    return list(requirement_events(world.grounded_constraints, (check,)))


@pytest.mark.parametrize("family", [
    "destination", "affordance", "compatibility", "preservation", "milestone_order", "goal_completion",
])
def test_known_false_is_not_hidden_by_true_or_unknown(worlds, family):
    for world, programs in worlds:
        rule = programs["grounded__" + family]
        rows = events(world, family, *(RequirementObservation(str(v), v) for v in (True, None, False)))
        assert [rule.check(row) for row in rows] == [True, True, False]
        assert all(row.phase == ("completion" if family == "goal_completion" else "immediate")
                   for row in rows)


def test_holding_and_capacity_do_not_use_the_aggregate_verdict(worlds):
    for world, programs in worlds:
        for repeat, known, occupied, unspecified, matches in product((False, True), repeat=5):
            facts = dict(idempotent=repeat, hand_known=known, held_exists=occupied,
                         subject_unspecified=unspecified, held_matches_subject=matches)
            row, = events(world, "holding", RequirementObservation("source", True, tuple(facts.items())))
            expected = repeat or not known or (occupied and (unspecified or matches))
            assert programs["grounded__holding"].check(row) == expected
        for capacity, known, occupied, matches in product((None, 0, 1), (False, True), (False, True), (False, True)):
            facts = dict(capacity_known=capacity is not None, capacity_positive=capacity == 1,
                         capacity_zero=capacity == 0, hand_known=known, held_exists=occupied,
                         held_matches_subject=matches)
            row, = events(world, "capacity", RequirementObservation("grasp", True, tuple(facts.items())))
            expected = capacity is None or (capacity == 1 and not (known and occupied and not matches))
            assert programs["grounded__capacity"].check(row) == expected


def test_access_guards_keep_different_evidence_policies(worlds):
    for world, programs in worlds[:2]:
        rule = programs["action_precondition__destination_open_if_known"]
        for opened, not_closed, closed, not_open in product((False, True), repeat=4):
            values = {"action:" + key: key == "putin" for key in world.actions}
            values.update({"fact:" + key: False for key in world.facts})
            values.update({"fact:destination_supplied": True, "fact:destination_observed_open": opened,
                           "fact:destination_observed_not_closed": not_closed,
                           "fact:destination_observed_closed": closed, "fact:destination_observed_not_open": not_open})
            assert rule.check(PredicateEvent("operation", values)) == (not closed and not not_open)
    for _, programs in worlds[2:]:
        rule = programs["open_before_enclosed_placement"]
        for supplied, blocked, opened in product((False, True), repeat=3):
            values = {"transition": True, "fact:next_is_placement": True, "fact:next_has_destination": True,
                      "fact:destination_is_enclosed": True, "fact:planning_facts_supplied": supplied,
                      "fact:open_observed_false": blocked, "fact:closed_observed_true": False,
                      "fact:destination_was_opened": opened}
            assert rule.check(PredicateEvent("transition", values)) == (opened or (supplied and not blocked))
