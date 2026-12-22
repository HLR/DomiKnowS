"""Task knowledge is graph concepts plus logical constraints, switchable by tier, and never leaks below its tier."""
import pytest

from ..knowledge import DEFAULT_TASK_KNOWLEDGE, LEVELS, apply_knowledge_argument, group_active
from ..task_policy import TaskRequirements, task_requirements
from ..world_graph import build_vlabench_world_graph, materialize_plan, set_knowledge_level, verify_plan_constraints

ENTITIES = ("apple", "bowl", "button0")
TASKS = DEFAULT_TASK_KNOWLEDGE.tasks()


def step(skill):
    key = "target_container_name" if skill == "place" else "target_entity_name"
    return {"name": skill, "params": {key: 1 if skill == "place" else 0}}


def lc_satisfaction(world, plan, task, interface, prefixes):
    """Evaluate the generic rules for this task and interface."""
    root = materialize_plan(plan, ENTITIES, world, task_context={"task": task, "planning_interface": interface})
    result = verify_plan_constraints(root, world)
    rows = [value for name, value in result.results.items()
            if name in prefixes]
    assert len(rows) == len(prefixes)
    if not plan:
        # Without a final operation these implications have no groundings.
        # The separate episode-level rules still decide empty-plan acceptance.
        assert all(row["verifyList"] == [] for row in rows)
        return True
    return all(row["satisfied"] == 100.0 for row in rows)


@pytest.fixture(scope="module")
def world():
    return build_vlabench_world_graph("task_knowledge_world", knowledge_level="task")


def candidates(expected, skills):
    other = lambda skill: next(s for s in skills if s != skill)
    yield tuple(expected)
    yield tuple(expected[:-1]) or (other(expected[0]),)
    yield tuple(expected) + (expected[0],)
    yield (other(expected[0]),) + tuple(expected[1:])
    yield tuple(expected[:-1]) + (other(expected[-1]),)


@pytest.mark.parametrize("task", [t for t in TASKS if DEFAULT_TASK_KNOWLEDGE.variants(t)])
def test_task_lcs_accept_exactly_the_declared_sequence(world, task):
    skills = [s for s in ("pick", "place", "press", "lift", "pull", "push", "pour", "open_door") if s in world.skills]
    for interface, expected in DEFAULT_TASK_KNOWLEDGE.variants(task):
        shown = interface or "full"
        for sequence in candidates(expected, skills):
            reference = TaskRequirements(expected_skills=tuple(expected), explicit_sequence=True)
            old = (len(sequence) == len(expected)
                   and all(reference.skill_allowed(i, skill) for i, skill in enumerate(sequence))
                   and reference.sequence_complete(len(sequence)))
            new = lc_satisfaction(world, [step(skill) for skill in sequence], task, shown,
                                  ("task__default__skill_sequence", "task__default__completion"))
            assert new == old, (task, shown, sequence, expected)


def test_complex_obligations_reject_short_or_incomplete_plans(world):
    for task, schema in DEFAULT_TASK_KNOWLEDGE.complex.items():
        full = [step(skill) for skill in schema.required_skills] * 2
        enough = full[:max(schema.min_operations, len(schema.required_skills))]
        assert lc_satisfaction(world, enough, task, "full", ("task__minimum_length", "task__required_skills")) == (
            len(enough) >= schema.min_operations and {s["name"] for s in enough} >= set(schema.required_skills))
        assert not lc_satisfaction(world, [step("pick")], task, "full", ("task__minimum_length", "task__required_skills")) or schema.min_operations <= 1 \
            and set(schema.required_skills) <= {"pick"}


def test_explicit_sequence_overrides_the_declared_one(world):
    task = "select_fruit"
    declared = DEFAULT_TASK_KNOWLEDGE.expected(task, "full")
    other = tuple(reversed(declared)) if len(declared) > 1 else declared + ("press",)
    requirements = task_requirements({"task": task, "task_skill_sequence": other}, world, ENTITIES)
    assert requirements.explicit_sequence and requirements.expected_skills == other


@pytest.mark.parametrize("level", ["grammar", "generic", "scene"])
def test_below_learned_no_task_fact_is_consulted(level):
    world = build_vlabench_world_graph(f"leak_{level}", knowledge_level=level)
    context = {"task": "select_fruit", "task_name": "select_fruit", "episode_id": "select_fruit/example1",
               "task_skill_sequence": ("pick", "place"), "planning_facts": {"required_skill_sequence": ["pick"]},
               "task_target_entity": "apple", "predicted_task": "select_fruit"}
    assert task_requirements(context, world, ENTITIES) == TaskRequirements()


@pytest.mark.parametrize("level,identity", [("task", "predicted"), ("learned", None)])
def test_predicted_task_identity_uses_only_the_predicted_task(level, identity):
    world = build_vlabench_world_graph("leak_learned", knowledge_level=level, task_identity=identity)
    assert (world.knowledge_state.level, world.knowledge_state.task_identity) == ("task", "predicted")
    context = {"task": "select_fruit", "task_skill_sequence": ("press",), "predicted_task": "select_toy"}
    requirements = task_requirements(context, world, ENTITIES)
    assert requirements.task == "select_toy" and not requirements.explicit_sequence
    assert task_requirements({"task": "select_fruit"}, world, ENTITIES).task is None
    set_knowledge_level(world, "task", "oracle")
    assert task_requirements(context, world, ENTITIES).task == "select_fruit"


def test_knowledge_and_task_identity_are_separate_flags():
    from .. import main
    from ..knowledge import default_level, default_task_identity, set_default_level, set_default_task_identity
    previous = default_level(), default_task_identity()
    parse = lambda *flags: main.build_parser().parse_args(["evaluate-planner", "--planning-dir", "d", *flags])
    try:
        assert apply_knowledge_argument(parse("--knowledge", "task", "--task-identity", "predicted")) == "task"
        assert default_task_identity() == "predicted"
        assert apply_knowledge_argument(parse("--knowledge", "metadata")) == "task"
        assert default_task_identity() == "oracle"
        assert apply_knowledge_argument(parse("--knowledge", "learned")) == "task"
        assert default_task_identity() == "predicted"
        with pytest.raises(ValueError, match="implies --task-identity predicted"):
            apply_knowledge_argument(parse("--knowledge", "learned", "--task-identity", "oracle"))
        assert "learned" not in LEVELS and "metadata" not in LEVELS
    finally:
        set_default_level(previous[0])
        set_default_task_identity(previous[1])


def test_task_rules_are_inactive_below_learned_and_follow_set_knowledge_level():
    world = build_vlabench_world_graph("tier_toggle", knowledge_level="generic")
    wrong = [step("press")]

    def names():
        root = materialize_plan(wrong, ENTITIES, world, task_context={"task": "select_fruit"})
        return set(verify_plan_constraints(root, world).results)

    assert not any(name.startswith("task__") for name in names())
    set_knowledge_level(world, "task")
    assert "task__default__skill_sequence" in names()
    set_knowledge_level(world, "generic")
    assert not any(name.startswith("task__") for name in names())


def test_levels_are_ordered_and_groups_nest():
    for index, level in enumerate(LEVELS):
        assert group_active(level, "causal") == (index >= 1)
        assert group_active(level, "generic") == (index >= 2)
        assert group_active(level, "scene") == (index >= 3)
        assert group_active(level, "task") == (index >= 4)
    assert LEVELS[0] == "grammar" and not any(group_active("grammar", g) for g in ("causal", "generic", "scene", "task"))


def test_metadata_observations_need_the_metadata_level():
    class Args:
        knowledge = "scene"
        observation_mode = "metadata-assisted"
    with pytest.raises(ValueError):
        apply_knowledge_argument(Args)


def test_grammar_level_activates_no_constraint_group():
    world = build_vlabench_world_graph("grammar_world", knowledge_level="grammar")
    for group, rules in world.knowledge_groups.items():
        assert rules and not any(rule.active for rule in rules), group
    set_knowledge_level(world, "generic")
    assert all(rule.active for rule in world.knowledge_groups["generic"])
    assert not any(rule.active for rule in world.knowledge_groups["scene"])
