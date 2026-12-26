"""Executable regression examples for the binding and temporal constraints."""
from dataclasses import replace
from itertools import permutations
import pytest

from domiknows.embodiedAgent.obligations import ablate
from domiknows.embodiedAgent.execution_lcs import hand_evidence
from domiknows.generation.grounded_facts import PlanningFacts, Operation
from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import (
    ENTITIES, build_eai_world_graph, policy_for, encode,
)
from test_regr.VLABenchAgentInterface.test.test_causal_knowledge_level import (
    compile_policy, op, verified, encode as venc, ENTITIES as VE, build_vlabench_world_graph,
)
from test_regr.VLABenchAgentInterface.semantics import PlanSemantics
from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS
from test_regr.VLABenchAgentInterface.task_policy import task_requirements, request_sequences


@pytest.fixture(scope="module")
def world():
    return build_eai_world_graph("binding_complements", include_default_constraints=True)


@pytest.mark.parametrize("text,expected", [
    ("POUR(cup, bowl)", True),
    ("not POUR(cup, bowl)", False),
    ("not POUR(apple, bowl)", True),
    ("not (not POUR(cup, bowl))", True),
    ("POUR(cup, bowl) then INSIDE(cup, bowl)", True),
    ("not POUR(cup, bowl) then INSIDE(cup, bowl)", False),
])
def test_occurrence_scope(world, text, expected):
    goal = replace(explicit_goal(text, ENTITIES, {}, {}), positive=frozenset({
        ("holds_rh", "character", "cup"), ("pourable", "cup")}))
    dfa, vocab = policy_for(world, goal.policy_context()["planning_facts"], tl_goal=text)
    assert dfa.accepts(encode(vocab, ("pour", "bowl"))) == expected
    assert score_observed_eai_goal(["pour", "bowl"], goal, world_bundle=world)["is_success"] == expected


@pytest.mark.parametrize("polarity,expected", [(True, False), (False, True), (None, False)])
def test_signed_absence(world, polarity, expected):
    atom = ("inside", "cup", "bowl")
    goal = replace(explicit_goal("not INSIDE(cup, bowl)", ENTITIES, {}, {}),
                   positive=frozenset([atom] if polarity is True else []),
                   negative=frozenset([atom] if polarity is False else []))
    assert score_observed_eai_goal([], goal, world_bundle=world)["is_success"] == expected
    dfa, vocab = policy_for(world, goal.policy_context()["planning_facts"], tl_goal="not INSIDE(cup, bowl)")
    assert dfa.accepts(encode(vocab, ("open", "apple"))) == expected


def test_binding_ablation_cannot_release_an_unbound_object():
    for disabled in ((), ("implicit_role",), ()):
        with ablate(*disabled):
            w = build_vlabench_world_graph("binding_causal", knowledge_level="causal")
            v, grammar, dfa = compile_policy(w, VE, operations=4)
            for target in (0, 1):
                plan = [op("pick", 0), op("place", target)]
                seq = venc(plan, v, w, VE)
                assert grammar.accepts(seq)
                expected = target == 1 and not disabled
                assert dfa.accepts(seq) == verified(plan, VE, w) == expected
            planning = PlanningFacts.parse({"initial_state": {"held": {"right": "apple"}}}, entities=VE)
            semantics = PlanSemantics(VE, SKILL_ARGUMENTS, planning)
            initial = semantics.initial_state()
            result, checks = semantics.grounded_transition(initial, "place", {"target_container_name": 1})
            if disabled:
                assert result == initial.grounded
                assert any(c.family == "holding" and c.satisfied is False for c in checks)
            else:
                assert ("at", "apple", "bowl") in result.facts.positive


def test_hand_conflict_permutations():
    for facts in permutations([("held", "right", "cup"), ("held", "right", "apple")]):
        args = ({}, facts, set(), lambda h,x: ("held", h, x))
        with pytest.raises(ValueError):
            hand_evidence(*args)
        with ablate("hand_consistent"):
            assert hand_evidence(*args) == ({}, set(), set())


def test_predecessor_activation_round_trip():
    rules = [dict(name="a", action="pick"), dict(name="b", action="place", requires=["a"])]
    plan = PlanningFacts.parse({"milestones": rules})
    with ablate("predecessors"):
        state, _ = plan.evaluate(plan.initial, Operation("place"))
        assert state.milestones == {"b"}
        raw = dict(milestones=rules, initial_state=dict(milestones=list(state.milestones)))
        assert PlanningFacts.parse(raw).initial.milestones == state.milestones
    with pytest.raises(ValueError, match="predecessor"):
        PlanningFacts.parse(raw)


@pytest.mark.parametrize("action", ["pull", "push"])
def test_first_untargeted_action_needs_no_held_object(action):
    world = build_vlabench_world_graph("untargeted_" + action, knowledge_level="metadata")
    req = task_requirements({"entities": VE, "planning_facts": {"required_skill_sequence": [action]}}, world, VE)
    language = request_sequences(world, 4, req)
    assert language.advance(language.start, action) is not None


def test_precedence_and_cycle():
    plan = PlanningFacts(default_destination="box", destinations=(("cup", "shelf"),),
                         action_destinations=(("pour", "cup", "bowl"),))
    assert plan.destination_for("pour", "cup") == "bowl"
    assert plan.destination_for("place", "cup") == "shelf"
    assert plan.destination_for("place", "apple") == "box"
    with pytest.raises(ValueError, match="cyclic"):
        PlanningFacts.parse({"milestones": [
            dict(name=key, action=key, requires=[other]) for key,other in zip("abc", "bca")]})


def test_profile_is_independent_of_requested_polarity(world):
    from test_regr.EmbodiedAgentInterface.observed_reward import prepare_observed_eai_goal
    sample = {"transition_model": """(define (problem completeness) (:domain virtualhome)
              (:objects cup bowl - object) (:init) (:goal (inside cup bowl)))"""}
    for closed in (False, True):
        for negative in (False, True):
            text = ("not " if negative else "") + "inside(cup, bowl)"
            goal = prepare_observed_eai_goal(dict(sample, tl_goal=text,
                         closed_world_predicates=["inside"] if closed else []), world_bundle=world)
            result = score_observed_eai_goal([], goal, world_bundle=world)
            assert result["is_success"] == (negative and closed)


def test_occurrence_presence_and_absence_are_complements(world):
    initial = frozenset({("holds_rh", "character", "cup"), ("pourable", "cup")})
    for tokens in ([], ["pour", "bowl"], ["pour", "bowl", "open", "apple"]):
        scores = []
        for prefix in ("", "not "):
            goal = replace(explicit_goal(prefix+"POUR(cup, bowl)", ENTITIES, {}, {}), positive=initial)
            scores.append(score_observed_eai_goal(tokens, goal, world_bundle=world)["is_success"])
        assert scores == [bool(tokens), not tokens]
