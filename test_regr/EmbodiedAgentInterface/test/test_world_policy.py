"""Acceptance must agree across both production EAI policy builders."""

import pytest

from test_regr.JointEmbodiedAgentInterface.utils.observed_eai import input_and_goal
from test_regr.JointEmbodiedAgentInterface.utils.planner_context import planner_context
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_runtime, build_joint_world_graph
from ..main import build_program


@pytest.fixture(scope="module")
def policies():
    actions = ("open", "close", "read", "left_place_inside")
    objects = ("cup", "bowl", "apple")
    tokens = ("<eos>", *actions, *objects)
    _, standalone = build_program(
        max_steps=8, vocab=tokens, object_tokens=objects, action_sequence_tokens=actions,
    )
    joint = build_joint_runtime(
        build_joint_world_graph("test_shared_eai"), tokens, max_eai_steps=8,
        eai_object_tokens=objects, eai_action_sequence_tokens=actions,
        max_vlabench_entities=2, max_vlabench_operations=1,
    )
    return standalone, joint


def bound(policies, row):
    standalone, joint = policies
    return (standalone.policy_for(row), joint.dfa_for("eai", planner_context("eai", row)))


def accepts(policy, *tokens):
    vocab = policy.adapter.vocabulary
    return policy.accepts([vocab.label_for_token(t) for t in (*tokens, "<eos>")])


def test_world_constraints_and_rebinding(policies):
    row = {"entities": ("apple", "bowl", "cup"), "planning_facts": {
        "initial_state": {"held": {"left": "apple"}}, "destinations": {"apple": "cup"},
    }}
    old = bound(policies, row)
    row["planning_facts"]["destinations"]["apple"] = "bowl"
    for before, after in zip(old, bound(policies, row)):
        assert len(before.rules) == 13
        assert not accepts(before, "left_place_inside", "bowl")
        assert accepts(after, "left_place_inside", "bowl")


@pytest.mark.parametrize("goal,good,bad", [
    ("open(cup)", ("open", "cup"), ("open", "cup", "close", "cup")),
    ("open(cup) then closed(cup)", ("open", "cup", "close", "cup"), ("close", "cup")),
    ("READ(cup)", ("read", "cup", "open", "bowl"), ("read", "bowl")),
    ("forn 1. x0. (open(x0))", ("open", "cup"), ("open", "cup", "open", "bowl")),
    ("exists x0. (open(x0))", ("open", "bowl"), ("close", "cup")),
    ("open(cup) and not open(bowl)", ("open", "cup"), ("open", "cup", "open", "bowl")),
])
def test_simpletl_checks_completed_operations_only(policies, goal, good, bad):
    row = {"tl_goal": goal, "entities": ("cup", "bowl"), "target_action_tokens": bad}
    for policy in bound(policies, row):
        assert not accepts(policy)
        assert accepts(policy, *good)
        assert not accepts(policy, *bad)


def test_initial_observations_and_eos_filtering(policies):
    row = {"tl_goal": "open(cup)", "transition_model":
           "(define (problem p) (:domain virtualhome) (:objects cup bowl - object) (:init (open cup)))"}
    context, _ = input_and_goal(row, policies[1].world.eai)
    for policy in (*bound(policies, row), policies[1].dfa_for("eai", context)):
        assert accepts(policy)
        assert accepts(policy, "<eos>")
        assert not accepts(policy, "close", "cup")
        assert not accepts(policy, "open", "apple")
    row["tl_goal"] = "open(cup) then closed(cup)"
    for policy in bound(policies, row):
        assert not accepts(policy)
        assert accepts(policy, "close", "cup")
        vocab = policy.adapter.vocabulary
        assert policy.allowed_tokens(policy.start_state, remaining_steps=2) == {vocab.label_for_token("close")}


def test_ambiguous_names_cannot_prove_negated_goals(policies):
    for row in (
        {"entities": ("cup_1", "cup_2"), "tl_goal": "not open(cup)"},
        {"tl_goal": "not open(cup.9)", "transition_model":
         "(define (problem p) (:domain igibson) (:objects cup_n_01_1 cup_n_01_2 - cup_n_01) (:init))"},
    ):
        for policy in bound(policies, row):
            assert not accepts(policy)
            assert not policy.allowed_tokens(policy.start_state, remaining_steps=7)


def test_simpletl_cannot_override_a_grounded_completion_requirement(policies):
    row = {"entities": ("cup", "bowl"), "tl_goal": "open(cup)",
           "planning_facts": {"initial_state": {"negative": [["open", "bowl"]]},
                              "goals": {"positive": [["open", "bowl"]]}}}
    for policy in bound(policies, row):
        assert not accepts(policy, "open", "cup")
        assert accepts(policy, "open", "cup", "open", "bowl")


def test_evaluation_distinguishes_failure_from_empty_success(policies, monkeypatch):
    from types import SimpleNamespace
    from .. import main
    from domiknows.generation.dfa.productive import SemanticSearchLimitExceeded

    def decode(program, bundle, row, max_steps):
        raise row["error"]

    monkeypatch.setattr(main, "dfa_constrained_sequence", decode)
    program = SimpleNamespace(populate_one=lambda *args, **kwargs: None)
    rows = [{"target_action_labels": [policies[0].vocabulary.eos_label], "error": exc} for exc in (
        SemanticSearchLimitExceeded("test budget"),
        ValueError("DFA masking removed every label from the logits"),
    )]
    score = main.sequence_score(program, policies[0], rows, 8, use_dfa=True)
    assert score["decode_failures"] == 2
    assert score["search_limit_failures"] == 1
    assert score["dfa_valid"] == score["exact_sequence"] == score["gt_state_success"] == 0
    assert score["world_constraint_declared"] == 13


@pytest.mark.parametrize("goal,initial,good,bad", [
    ("TOUCH(cat) then NEXT_TO(character, cat)", "",
     "find cat touch cat", "find dog touch cat"),
    ("POUR(water, cup) then INSIDE(water, cup)", "(pourable water)",
     "grab soap grab water pour cup", "grab soap pour cup"),
    ("HOLDS_RH(character, cup)", "(pourable water)",
     "grab water pour cup grab cup", "grab water grab cup"),
    ("inside(apple, jar) and cooked(apple)", "(inside apple pan)",
     "slice apple cook apple_part_0 cook apple_part_1 right_grasp pan right_transfer_contents_inside jar",
     "slice apple cook apple_part_0 right_grasp pan right_transfer_contents_inside jar"),
    ("cooked(apple)", "", "slice apple cook apple_part_0 cook apple_part_1",
     "cook apple_part_0 cook apple_part_1"),
    ("not stained(cup)", "(stained cup)",
     "left_grasp cup left_place_inside dishwasher_1 toggle_on dishwasher_1", "toggle_on dishwasher_1"),
    ("nextto(shelf, cup) and onfloor(cup, room_floor_1)", "",
     "left_grasp cup left_place_nextto_ontop shelf_room_floor_1",
     "left_grasp cup left_place_nextto_ontop shelf_room_floor_2"),
    ("nextto(apple, cup)", "",
     "left_grasp cup left_place_nextto apple", "left_grasp cup left_place_nextto apple left_grasp cup"),
])
def test_scene_transitions(policies, goal, initial, good, bad):
    from ..observed_reward import prepare_observed_eai_goal, score_observed_eai_goal

    world = policies[1].world.eai
    sample = {"tl_goal": goal, "transition_model": f"""(define (problem p) (:domain igibson)
              (:objects cat dog water cup soap apple pan jar dishwasher_1 shelf room_floor_1 - object)
              (:init {initial}))"""}
    observed = prepare_observed_eai_goal(sample, world_bundle=world)
    assert score_observed_eai_goal(good.split(), observed, world_bundle=world)["is_success"]
    assert not score_observed_eai_goal(bad.split(), observed, world_bundle=world)["is_success"]


def test_actual_scene_preserves_instances_and_normalizes_names(policies):
    from ..observed_reward import prepare_observed_eai_goal, score_observed_eai_goal

    world = policies[1].world.eai
    row = {
        "scene_key": "packing_boxes_for_household_move_or_trip_0_Ihlen_1_int_0_2021-06-08_19-16-19",
        "tl_goal": "forall x0. (not shirt_n_01(x0) or inside(x0, carton.0))",
        "transition_model": "(define (problem p) (:domain igibson) (:objects shirt - shirt_n_01) (:init))",
    }
    observed = prepare_observed_eai_goal(row, world_bundle=world)
    plan = "left_grasp t_shirt_0 left_place_inside carton_0 right_grasp t_shirt_1 right_place_inside carton_0".split()
    assert score_observed_eai_goal(plan, observed, world_bundle=world)["is_success"]
    assert not score_observed_eai_goal(plan[:4], observed, world_bundle=world)["is_success"]
    assert not score_observed_eai_goal(plan + ["left_grasp", "t_shirt_9"], observed, world_bundle=world)["is_success"]


def test_live_behavior_graph_binds_exact_objects_before_goal_resolution(policies):
    row = {
        "transition_model": "(define (problem p) (:domain igibson) (:objects table - object) (:init))",
        "tl_goal": "nextto(cup, bowl)",
        "behavior_initial_graph": {
            "nodes": {n: {"category": n, "properties": [], "states": []} for n in ("cup", "bowl")},
            "edges": [{"relation": "nextto", "from_name": "bowl", "to_name": "cup"}],
        },
    }
    context, _ = input_and_goal(row, policies[1].world.eai)
    for policy in (*bound(policies, row), policies[1].dfa_for("eai", context)):
        assert accepts(policy)
    row["behavior_initial_graph"]["edges"].clear()
    for policy in bound(policies, row):
        assert not accepts(policy)


def test_behavior_support_and_compound_placements(policies):
    from ..observed_reward import prepare_observed_eai_goal, score_observed_eai_goal

    world = policies[1].world.eai
    scene = {
        "nodes": {n: {"category": n, "properties": [], "states": []}
                  for n in ("shoe", "table", "room_floor_1", "room_floor_2")},
        "edges": [{"relation": "onfloor", "from_name": "table", "to_name": "room_floor_1"}],
    }

    def check(goal, plan):
        observed = prepare_observed_eai_goal({
            "transition_model": "(define (problem p) (:domain igibson) (:objects) (:init))",
            "tl_goal": goal, "behavior_initial_graph": scene,
        }, world_bundle=world)
        return score_observed_eai_goal(plan.split(), observed, world_bundle=world)["is_success"]

    assert check("onfloor(shoe, room_floor.1)", "left_grasp shoe left_place_under table")
    assert check("onfloor(shoe, room_floor.1)", "left_grasp shoe left_place_nextto room_floor_1")
    assert not check("under(shoe, table)", "left_grasp shoe left_place_under table left_grasp table")
    assert not check("touching(shoe, table)", "left_grasp shoe left_place_ontop table")
    goal = "nextto(table, shoe) and onfloor(shoe, room_floor.2)"
    assert check(goal, "left_grasp shoe left_place_nextto_ontop table_room_floor_2")
    assert not check("nextto(shoe, table)", "left_grasp shoe left_place_nextto_ontop table")
    assert not check("onfloor(shoe, room_floor.2)", "left_grasp shoe left_place_nextto_ontop shoe_room_floor_2")


@pytest.mark.parametrize("kind,goal,plan", [
    ("not", "not open(cup)", ("open", "cup")),
    ("not", "not (open(cup) then closed(cup))", ("open", "cup", "close", "cup")),
    ("temporal_witness", "open(cup) then open(cup)", ("open", "cup")),
])
def test_editing_declared_operator_changes_both_policies(policies, monkeypatch, kind, goal, plan):
    from domiknows.graph.logicalConstrain import andL, notL
    from ..utils import goal_constraints as gc

    row = {"entities": ("cup",), "tl_goal": goal}
    assert [accepts(d, *plan) for d in bound(policies, row)] == [False, False]
    bundle = gc.build_goal_operator(kind, 1 if kind == "not" else 2)
    rule = next(lc for lc in bundle.graph.logicalConstrains.values() if lc.headLC)
    with bundle.graph:
        # Cancel negation or remove the time restriction while retaining term truth.
        edited = (notL(rule.e[2]) if kind == "not" else
                  andL(bundle.operands[0]("evaluation"), bundle.operands[0]("evaluation")))
    edited.headLC = False
    rule.e[2] = edited
    changed = gc.compile_goal_operator(bundle)
    original = gc._operator_program
    monkeypatch.setattr(gc, "_operator_program",
                        lambda k, a, n: changed if k == kind else original(k, a, n))
    assert [accepts(d, *plan) for d in bound(policies, row)] == [True, True]


def test_configured_counts_apply_to_both_policies_and_empty_goal():
    actions, objects = ("open", "close", "clean"), ("cup", "bowl")
    tokens = ("<eos>", *actions, *objects)
    _, standalone = build_program(
        max_steps=8, vocab=tokens, object_tokens=objects, action_sequence_tokens=actions,
        required_tokens={"open": 2}, forbidden_tokens=("clean",))
    joint = build_joint_runtime(
        build_joint_world_graph("test_joint_counts"), tokens, max_eai_steps=8,
        eai_object_tokens=objects, eai_action_sequence_tokens=actions,
        eai_required_tokens={"open": 2}, eai_forbidden_tokens=("clean",),
        max_vlabench_entities=2, max_vlabench_operations=1)
    row = {"entities": objects, "semantic_action_permissions": ("clean",), "tl_goal": "not closed(cup)"}
    for d in bound((standalone, joint), row):
        assert d.adapter.goal_satisfied(d.adapter.start_state)
        assert not accepts(d)
        assert not accepts(d, "open", "cup")
        assert accepts(d, "open", "cup", "open", "bowl")
        assert not accepts(d, "clean", "cup", "open", "cup", "open", "bowl")
        # A count DFA can encode a forbidden transition with a dead state.
        allowed = d.allowed_tokens(d.start_state, remaining_steps=8)
        assert d.adapter.vocabulary.label_for_token("clean") not in allowed
        assert d.adapter.vocabulary.label_for_token("open") in allowed


def test_legacy_placeholder_is_absent_from_observed_program():
    from ..reward import _ActionEvent, _simulate_events, apply_observed_action
    from ..utils.state_effects import state_effect_program

    legacy = {r.name for r in state_effect_program(include_legacy=True).rules}
    observed = {r.name for r in state_effect_program(include_legacy=False).rules}
    assert legacy - observed == {"legacy_unbound_placement"}
    assert len(observed) == 14
    event = _ActionEvent("left_place_inside", ("cup",))
    assert ("inside", "object", "cup") in _simulate_events([event])[0][-1]
    assert ("inside", "object", "cup") not in apply_observed_action(event, set())


@pytest.mark.parametrize("settings", [
    {"required_tokens": {"absent": 1}}, {"forbidden_tokens": ["absent"]},
    {"required_tokens": {"open": 0}}, {"required_tokens": {"open": 4}},
    {"required_tokens": {"open": 1}, "forbidden_tokens": ["open"]},
])
def test_invalid_token_count_configuration_fails_early(settings):
    from ..graph import create_generation_graph
    with pytest.raises(ValueError):
        create_generation_graph(max_steps=4, vocab=("<eos>", "open", "cup"), **settings)


def test_eai_token_count_command_lines(monkeypatch):
    import sys
    from ..main import parse_args
    from test_regr.JointEmbodiedAgentInterface.main import build_parser

    options = ["--require-token", "open=2", "--require-token", "close=1", "--forbid-token", "clean"]
    monkeypatch.setattr(sys, "argv", ["eai", *options])
    joint = [s.replace("--", "--eai-") for s in options]
    for args in (parse_args(), build_parser().parse_args(["train-agent", "--two-stage", *joint])):
        assert args.eai_required_tokens == {"open": 2, "close": 1}
        assert args.eai_forbidden_tokens == ["clean"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train-agent", "--two-stage", *joint, "--eai-require-token", "open=1"])
