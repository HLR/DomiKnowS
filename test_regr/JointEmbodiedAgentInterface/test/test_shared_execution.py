"""Counterexamples at public task binding, parser, scorer and monitor boundaries."""
from dataclasses import replace
from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.execution_lcs import (
    eligible, hand_evidence, owns, requirements, target_match, prefix_obligations,
)
from domiknows.embodiedAgent.history import proven
from domiknows.embodiedAgent.obligations import ablate, holds
from domiknows.generation.grounded_facts import (
    PlanningFacts, Operation, RequirementObservation,
)
from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import (
    ENTITIES, build_eai_world_graph, policy_for, encode,
)
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import observed_arguments
from test_regr.VLABenchAgentInterface.knowledge.complex_lcs import ComplexMonitor
from test_regr.VLABenchAgentInterface.task_policy import task_requirements, request_sequences
from test_regr.VLABenchAgentInterface.world_graph import build_vlabench_world_graph


@pytest.mark.parametrize("verb,argument,goal_text,cap", [
    ("open", "cup", "OPEN(cup)", "can_open"),
    ("pour", "bowl", "INSIDE(cup, bowl)", "pourable"),
])
def test_execution_and_goal_are_both_required(verb, argument, goal_text, cap):
    world = build_eai_world_graph("score_" + verb, include_default_constraints=True)
    initial = {("holds_rh", "character", "cup")} if verb == "pour" else set()
    for ok in (False, True):
        observation = {(cap, "cup")}
        goal = replace(explicit_goal(goal_text, ENTITIES, {}, {}),
                       positive=frozenset(initial | (observation if ok else set())),
                       negative=frozenset() if ok else frozenset(observation))
        score = score_observed_eai_goal([verb, argument], goal, world_bundle=world)
        dfa, vocab = policy_for(world, goal.policy_context()["planning_facts"], tl_goal=goal_text)
        assert score["is_success"] == dfa.accepts(encode(vocab, (verb, argument))) == ok
        assert score["recall"] == 1.0


def test_history_binding_and_right_hand():
    world = build_vlabench_world_graph("execution_prefix", knowledge_level="metadata")
    entities = ("apple", "bowl", "cup")

    def bind(**facts):
        return task_requirements({"entities": entities, "planning_facts": facts}, world, entities)

    with pytest.raises(ValueError, match="cycle"):
        bind(completed_skill_prefix=("press", "press"), skill_cycle=("pick", "place"))
    bind(completed_skill_prefix=("pick", "place", "press"))
    bind(completed_skill_prefix=("pick", "place"), skill_cycle=("pick", "place"))
    with pytest.raises(ValueError, match="held"):
        bind(completed_skill_prefix=("pick", "press"))
    for hand in ("right", "left"):
        req = bind(required_skill_sequence=["place"], initial_state={"held": {hand: "apple"}})
        if hand == "right":
            request_sequences(world, 6, req)
        else:
            with pytest.raises(ValueError, match="held"):
                request_sequences(world, 6, req)


def test_partial_complex_evidence():
    monitor = ComplexMonitor(SimpleNamespace(relay=lambda vs: [
        ("goal_completion", RequirementObservation(str(i), v)) for i, v in enumerate(vs)]), "", {})
    partial, = monitor._checks((True, None))
    assert partial.satisfied is None and partial.missing and not proven(partial)
    assert monitor._checks((False, None))[0].satisfied is False
    assert proven(monitor._checks((True, True))[0])


def test_parse_conflicting_effects_under_ablation():
    atom = ("open", "box")
    raw = {"effects": {"open": {"positive": [atom], "negative": [atom]}}}
    for disabled in (False, True, False):
        if not disabled:
            with pytest.raises(ValueError, match="contradictory"):
                PlanningFacts.parse(raw, entities=("box",))
            continue
        with ablate("consistent"):
            plan = PlanningFacts.parse(raw, entities=("box",))
            state, _ = plan.evaluate(plan.initial, Operation("open", "box"))
            assert state.facts.truth(atom) is None


def test_entity_decomposition_and_roles():
    assert eligible(False, True, True)
    args = ("grab", "apple_part_0", {"apple"}, set())
    assert observed_arguments(*args, set()) is None
    assert observed_arguments(*args, {("sliced", "apple")}) == ("apple_part_0",)
    assert target_match(False, False, None, "cup", "cup")
    assert not target_match(True, False, "cup", "cup", "cup")
    with ablate("eligible_entity", "part_exists", "role_match"):
        assert not eligible(False, True, True)
        assert observed_arguments(*args, {("sliced", "apple")}) is None
        assert not target_match(False, False, None, "cup", "cup")


def test_capability_ownership_and_consistency():
    args = dict(grasp=False, opening=False, pour=True, placement=True, visual=True)
    assert requirements("cup", **args)["affordances"] == (("cup", "pourable"),)
    assert owns((("right", "cup"),), "right", "cup")
    atom = ("held", "right", "cup")
    with pytest.raises(ValueError):
        hand_evidence((("right", "box"),), {atom}, set(), lambda h, x: ("held", h, x))
    with ablate("capability", "owns_role", "historical_position", "outstanding"):
        assert not requirements("cup", **args)["affordances"]
        assert not owns((("right", "cup"),), "right", "cup")
        prefix_obligations(("pick",), None, ("place",), ())


@pytest.mark.parametrize("name,inputs,normal", [
    ("propagate", dict(linked=True, relation_allowed=True, bound=True), True),
    ("hand_consistent", dict(known=True, observed=True, same=False, assigned=True, denied=False), False),
    ("expanded_step", dict(schema=True, pointer=True, check_distinct=True, self_transfer=True,
                           fixture=False, repeated=False, wrong_target=False, inaccessible=False), False),
    ("expansion_agrees", dict(declared=True, known=False, same=False), False),
    ("ordered_witness", dict(present=True, first=False, later=True), True),
    ("criterion_proof", dict(criterion=True, complete=True), True),
    ("successful_plan", dict(execution=True, goal=True), True),
])
def test_execution_rule_activation(name, inputs, normal):
    assert holds(name, **inputs) is normal
    with ablate(name):
        assert holds(name, **inputs) is not normal
    assert holds(name, **inputs) is normal
