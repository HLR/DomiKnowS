"""End-to-end counterexamples for shared examples 74-85."""
from dataclasses import replace
from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.binding_lcs import ready, history_complete
from domiknows.embodiedAgent.interval_lcs import Event, resource
from domiknows.embodiedAgent.obligations import ablate
from domiknows.generation.grounded_facts import PlanningFacts, Operation
from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import (
    ENTITIES, build_eai_world_graph, policy_for, encode,
)
from test_regr.VLABenchAgentInterface.semantics import PlanSemantics
from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS


@pytest.fixture(scope="module")
def world():
    return build_eai_world_graph("interval_goals", include_default_constraints=True)


@pytest.mark.parametrize("text,off,expected", [
    ("not POUR(cup, bowl) then INSIDE(cup, bowl)", (), False),
    ("not (POUR(cup, bowl) or POUR(cup, bowl)) then INSIDE(cup, bowl)", (), False),
    ("not (POUR(cup, bowl) or READ(apple)) then INSIDE(cup, bowl)", (), False),
    ("not (INSIDE(cup, apple) then INSIDE(cup, bowl))", (), False),
    ("not (POUR(cup, bowl) or READ(apple)) then INSIDE(cup, bowl)", ("suffix_scope",), True),
    ("not POUR(cup, bowl)", ("occurs",), False),
    ("not POUR(cup, bowl)", ("scope",), False),
    ("not POUR(apple, bowl)", ("covered",), False),
    ("not POUR(apple, bowl)", (), True),
    ("POUR(cup, bowl)", ("occurs",), False),
    ("POUR(cup, bowl)", ("scope",), False),
    ("POUR(cup, bowl) then INSIDE(cup, bowl)", (), True),
    ("POUR(cup, bowl) then POUR(cup, bowl)", (), False),
])
def test_interval(world, text, off, expected):
    goal = replace(explicit_goal(text, ENTITIES, {}, {}), positive=frozenset({
        ("holds_rh", "character", "cup"), ("pourable", "cup")}))
    tokens = ["open", "apple", "pour", "bowl"]
    with ablate(*off):
        dfa, vocab = policy_for(world, goal.policy_context()["planning_facts"], tl_goal=text)
        assert dfa.accepts(encode(vocab, tokens)) == expected
        assert score_observed_eai_goal(tokens, goal, world_bundle=world)["is_success"] == expected


def test_binding_guard_controls_commit():
    assert not ready(None, "cup", True)
    with ablate("binding_ready"):
        assert ready(None, "cup", True)
    assert not ready(None, "cup", True)


@pytest.mark.parametrize("off", [(), ("scope",), ("occurs",), ("event_visible",), ("transition_commit",)])
def test_history(off):
    monitor = SimpleNamespace(tracks_history=True, operation=lambda state, op: ())
    plan = PlanningFacts(monitors=(monitor,))
    sem = PlanSemantics(("apple", "bowl"), SKILL_ARGUMENTS, plan)
    with ablate(*off):
        state = sem.advance(sem.initial_state(), "pick", {"target_entity_name": 0})
    assert state.completed_skills == (set() if off else {"pick"})
    assert state.visited_picks == (set() if off else {"apple"})
    assert state.grounded.performed == (set() if off else {("pick", "apple", None)})
    assert len(state.grounded.events) == state.completed_operations == int(not off)


def test_commit_and_attempt():
    p = PlanningFacts.parse({"initial_state": {"held": {"right": "cup"}},
                             "destinations": {"cup": "bowl"}}, entities=ENTITIES)
    op = Operation("place", "cup", "apple", requires_held=True, release=True)
    effect = {("at", "cup", "apple")}
    actual, checks = p.evaluate(p.initial, op, positive=effect)
    assert actual == p.initial
    assert any(c.family == "destination" and c.satisfied is False for c in checks)
    preview, _ = p.evaluate(p.initial, op, positive=effect, attempted_effects=True)
    assert effect <= preview.facts.positive
    with ablate("valid_requirement"):
        assert p.evaluate(p.initial, op, positive=effect)[0] == preview


def test_repeated_history():
    assert not history_complete(2, 2, ["pick", "pick"], ["pick", "place"])
    assert history_complete(2, 2, ["pick", "pick"], ["pick", "pick"])
    a = Event(0, "pick", "agent", "right", "apple", None)
    assert not a.visible(True, a)
    assert replace(a, step=1).visible(True, a)
    assert not a.matches(replace(a, hand="left"))


@pytest.mark.parametrize("strict,held,expected", [
    (True, {}, False), (False, {}, None), (False, {"right": None}, False),
    (True, {"right": "apple"}, True), (True, {"left": "apple"}, False)])
def test_resource(strict, held, expected):
    p = PlanningFacts.parse({"initial_state": {"held": held}, "strict_resources": strict},
                            entities=("apple", "bowl"))
    sem = PlanSemantics(("apple", "bowl"), SKILL_ARGUMENTS, p)
    _, checks = sem.grounded_transition(sem.initial_state(), "push", {"target_container_name": 1})
    assert next(c.satisfied for c in checks if c.family == "holding") is expected
    assert resource(True, "right" in held, held.get("right") is not None, True,
                    strict=strict) == (expected is not False)


def test_targeted_resource_decoding_and_verification():
    from test_regr.VLABenchAgentInterface.test.test_grounded_constraints import (
        build_constraint_runtime, labels, verified, ENTITIES as visual_entities,
    )
    runtime = build_constraint_runtime(max_entities=4, max_operations=4, name_prefix="interval_resources")
    for strict, hands, targeted, expected in (
        (True, {}, True, False), (False, {}, True, True), (True, {}, False, True),
        (True, {"right": "apple"}, True, True), (True, {"left": "apple"}, True, False),
        (False, {"right": None}, True, False),
    ):
        facts = {"initial_state": {"held": hands}, "strict_resources": strict,
                 "required_skill_sequence": ["push"]}
        policy = runtime.dfa_for("vlabench", {"entities": visual_entities, "planning_facts": facts})
        plan = [{"name": "push", "params": {"target_container_name": 2} if targeted else {}}]
        decoded, checked = policy.accepts(labels(runtime, plan)), verified(runtime, policy, plan)
        assert (decoded, checked) == (expected, expected), facts


def test_coverage_survives_rebinding():
    from test_regr.EmbodiedAgentInterface.utils.planner_context import eai_context
    assert eai_context(eai_context({"closed_world_predicates": ()}))["closed_world_predicates"] == ()


def test_missing_step_does_not_prove_absence(world):
    from test_regr.EmbodiedAgentInterface.observed_reward import observed_goal_outcomes
    goal = explicit_goal("not POUR(cup, bowl)", ENTITIES, {}, {})
    assert observed_goal_outcomes(goal, [frozenset()], [], world) == (True,)
    assert observed_goal_outcomes(goal, [frozenset(), frozenset()], [], world) == (False,)


def test_subtask_reset_only_drops_local_history():
    sem = PlanSemantics(("apple", "bowl"), SKILL_ARGUMENTS)
    initial = replace(sem.initial_state(), subtask_destinations=("bowl",), former_destinations=frozenset({"bowl"}))
    for disabled in ((), ("reset_history",), ()):
        with ablate(*disabled):
            s = sem.advance(initial, "pick", {"target_entity_name": 0})
            assert s.former_destinations == {"bowl"}
            assert s.subtask_destinations == (("bowl",) if disabled else ())


def test_duplicate_obligations_in_both_consumers():
    from test_regr.VLABenchAgentInterface.test.test_grounded_constraints import (
        build_constraint_runtime, labels, verified, ENTITIES as visual_entities, operation,
    )
    runtime = build_constraint_runtime(max_entities=4, max_operations=4, name_prefix="repeated_requirements")
    plan = [operation("pick", 0), operation("place", 2)]
    for count, disabled, expected in [(1, (), True), (2, (), False), (1, ("occurs",), False)]:
        with ablate(*disabled):
            policy = runtime.dfa_for("vlabench", {"entities": visual_entities, "required_skills": ["pick"] * count})
            results = policy.accepts(labels(runtime, plan)), verified(runtime, policy, plan)
            assert results == (expected, expected)
