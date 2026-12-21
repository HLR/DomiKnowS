"""The shared task declarations must govern both production DFA builders."""

import pytest

from domiknows.generation.dfa.vocabulary import TokenVocabulary
from domiknows.generation.grounded_facts import PlanningFacts
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_runtime, build_joint_world_graph
from ..plan_codec import plan_to_tokens
from ..reachability import ReachablePlanDFA
from ..training import build_constraint_runtime
from ..world_graph import materialize_plan, verify_plan_constraints
from .test_articulated_goals import cool_context, op, study_context


@pytest.fixture(scope="module", params=("standalone", "joint", "metadata"))
def runtime(request):
    if request.param == "metadata":
        return build_constraint_runtime(max_entities=6, max_operations=4, name_prefix="metadata_guards",
                                        annotate_history=False)
    if request.param == "standalone":
        return build_constraint_runtime(max_entities=6, max_operations=4, name_prefix="task_guards")
    return build_joint_runtime(
        build_joint_world_graph("joint_task_guards"),
        TokenVocabulary(("<eos>", "open", "box"), eos_token="<eos>"),
        max_eai_steps=4, eai_object_tokens=("box",), eai_action_sequence_tokens=("open",),
        max_vlabench_entities=6, max_vlabench_operations=4,
    )


def labels(policy, plan):
    adapter = policy.adapter
    return [adapter.vocabulary.label_for_token(t)
            for t in plan_to_tokens(plan, adapter.entities, world=adapter.world)]


@pytest.mark.parametrize("task,minimum", [("cool_drink", 2), ("manage_study_table", 3), ("texas_holdem", 2)])
def test_missing_observations_do_not_waive_task_history(runtime, task, minimum):
    entities = ("apple", "bowl", "button", "laptop")
    policy = runtime.dfa_for("vlabench", {"task": task, "entities": entities})
    rule = f"task__{task}__obligations"
    assert rule in {r.name for r in policy.rules}
    press = [op("press", 2)]
    world = policy.adapter.world
    root = materialize_plan(press, entities, world, policy=policy)
    assert verify_plan_constraints(root, world).results[rule]["satisfied"] < 100
    assert not policy.accepts(labels(policy, []))
    assert not policy.accepts(labels(policy, press))
    assert not policy.accepts(labels(policy, [op("pick", 0), {"name": "lift", "params": {}}]))
    placed = [op("pick", 0), op("place", 1)]
    assert policy.accepts(labels(policy, placed)) == (minimum == 2)
    if minimum == 3:
        assert policy.accepts(labels(policy, placed + [op("open_laptop", 3)]))


def satisfied_context(task):
    if task == "cool_drink":
        ctx = cool_context()
        ctx["planning_facts"]["initial_state"] = {
            "positive": [["inside", "drink", "fridge"], ["closed", "fridge"]]}
        return ctx
    if task == "manage_study_table":
        ctx = study_context(1.3, task)
        ctx["planning_facts"]["initial_state"] = {"negative": [["inside", "book", "shelf"]]}
        return ctx
    cards = ["card" + str(i) for i in range(5)]
    return {"task": task, "entities": (*cards, "mat"), "planning_facts": {
        "initial_state": {"positive": [["at", c, "mat"] for c in cards]},
        "poker_selection": {"destination": "mat", "cards": [
            {"entity": c, "rank": 10 + i, "suit": "clubs", "face_observed": True}
            for i, c in enumerate(cards)]}}}


@pytest.mark.parametrize("task", ["cool_drink", "manage_study_table", "texas_holdem"])
def test_proven_initial_goal_preserves_empty_plan_only(runtime, task):
    context = satisfied_context(task)
    policy = runtime.dfa_for("vlabench", context)
    assert policy.accepts(labels(policy, []))
    rebound = runtime.dfa_for("vlabench", {**context, "planning_facts": policy.adapter.requirements.planning})
    assert rebound.accepts(labels(rebound, []))
    assert policy.action_reachability().can_reach(remaining_actions=0) is True
    assert policy.adapter.vocabulary.eos_label in policy.allowed_tokens(policy.start_state, remaining_steps=1)
    native = ReachablePlanDFA({91: b"[", 93: b"]"}, 200, policy=policy,
                              entity_count=len(context["entities"]), max_operations=4,
                              grammar_profile="world", causal=False)
    assert native.accepts([91, 93, 200])
    context["planning_facts"]["initial_state"] = {}
    unknown = runtime.dfa_for("vlabench", context)
    assert not unknown.accepts(labels(unknown, []))
    assert policy.accepts(labels(policy, []))


def test_explicit_requests_and_unsatisfied_goals_still_block_empty_plan(runtime):
    context = satisfied_context("cool_drink")
    context["task_skill_sequence"] = ("pick", "place")
    policy = runtime.dfa_for("vlabench", context)
    assert not policy.accepts(labels(policy, []))
    del context["task_skill_sequence"]
    context["planning_facts"]["goals"] = {"positive": [["open", "fridge"]]}
    policy = runtime.dfa_for("vlabench", context)
    assert not policy.accepts(labels(policy, []))


@pytest.mark.parametrize("task", ["cool_drink", "manage_study_table", "texas_holdem"])
def test_unrelated_satisfied_goal_cannot_replace_task_evidence(runtime, task):
    entities = ("apple", "bowl")
    goal = {"positive": [["clean", "apple"]]}
    raw = {"initial_state": goal, "goals": goal}
    for facts in (raw, PlanningFacts.parse(raw, entities=entities)):
        context = {"task": task, "entities": entities, "planning_facts": facts}
        policy = runtime.dfa_for("vlabench", context)
        assert not policy.accepts(labels(policy, []))


def test_satisfied_goal_cannot_end_an_unfinished_skill_cycle(runtime):
    context = satisfied_context("cool_drink")
    context["planning_facts"].update(completed_skill_prefix=["pick", "place"],
                                     skill_cycle=["pick", "place", "close_door"])
    policy = runtime.dfa_for("vlabench", context)
    assert not policy.accepts(labels(policy, []))
