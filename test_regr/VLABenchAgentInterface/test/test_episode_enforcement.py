"""Exercise the same request through both production VLABench builders."""
import pytest

from test_regr.JointEmbodiedAgentInterface.utils.planner_context import planner_context
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_runtime, build_joint_world_graph
from ..dataset import ground_planning_facts
from ..knowledge import default_level, set_default_level
from ..training import build_constraint_runtime


@pytest.fixture(scope="module", params=("standalone", "joint"))
def runtime(request):
    previous = default_level()
    set_default_level("task")
    try:
        if request.param == "standalone":
            return build_constraint_runtime(max_entities=8, max_operations=4)
        return build_joint_runtime(
            build_joint_world_graph("vl_episode_tests"), ("<eos>", "open", "box"), max_eai_steps=4,
            eai_object_tokens=("box",), eai_action_sequence_tokens=("open",),
            max_vlabench_entities=8, max_vlabench_operations=4)
    finally:
        set_default_level(previous)


def policy(runtime, **kw):
    row = {"entities": ("apple", "bowl", "button0", "button1"), **kw}
    return runtime.dfa_for("vlabench", planner_context("vlabench", row))


def accepts(dfa, *steps):
    names = {"pick": "target_entity_name", "place": "target_container_name", "press": "target_entity_name"}
    tokens = []
    for step in steps:
        skill, *arg = step.split()
        tokens.append("skill:" + skill)
        if arg:
            tokens.extend(("arg:" + names[skill], "obj:" + arg[0]))
    return dfa.accepts([dfa.adapter.vocabulary.label_for_token(t) for t in (*tokens, "<eos>")])


def test_requested_obligations_and_cached_bounds(runtime):
    plan = ("pick 0", "place 1")
    assert accepts(policy(runtime), *plan)
    assert not accepts(policy(runtime, min_operations=3), *plan)
    assert not accepts(policy(runtime, required_skills=("open_door",)), *plan)
    assert not accepts(policy(runtime, required_skills=("unknown",)), *plan)
    assert accepts(policy(runtime, min_operations=3, required_skills=("lift",)), "pick 0", "lift", "place 1")
    assert accepts(policy(runtime, min_operations=2, required_skills=("place",)), *plan)
    with pytest.raises(ValueError):
        policy(runtime, min_operations=-1)


def test_episode_answers_and_pattern_completion(runtime):
    press = policy(runtime, press_answer=True)
    assert accepts(press, "press 2")
    assert press.step(press.start_state, press.adapter.vocabulary.label_for_token("skill:pick")) is None
    assert not accepts(press, "press 2", "press 3")
    assert not accepts(press, "pick 0", "place 1")
    scoped = policy(runtime, object_candidates=(("press", "target_entity_name", (2,)),))
    assert accepts(scoped, "press 2")
    assert not accepts(scoped, "press 3")
    limited = policy(runtime, scene_bound=3)
    assert accepts(limited, "press 2")
    assert not accepts(limited, "press 3")
    assert not accepts(policy(runtime, scene_bound=1), "pick 0", "place 1")
    chosen = policy(runtime, chosen_patterns=(("pick", "lift", "place"),))
    assert not accepts(chosen, "pick 0", "lift")
    assert not accepts(chosen, "press 2")
    assert accepts(chosen, "pick 0", "lift", "place 1")
    ambiguous = policy(runtime, chosen_patterns=(("pick", "lift"), ("pick", "lift", "place")))
    assert accepts(ambiguous, "pick 0", "lift")
    assert accepts(ambiguous, "pick 0", "lift", "place 1")


def test_metadata_requires_measured_reflection(runtime, tmp_path):
    buttons = ("button0", "button1", "button2")
    scene = [{"name": name, "class": "Button"} for name in buttons]
    mirror = {"name": "mirrors", "class": "Mirrors", "reflectance": [.9, .2, .5]}
    def grounded():
        facts, _ = ground_planning_facts("reflection_qa", "medium reflection ratio",
            {"components": [*scene, mirror]}, buttons, tmp_path, observation_mode="metadata-assisted")
        return policy(runtime, entities=buttons, task="reflection_qa", planning_facts=facts)
    unknown = grounded()
    assert not any(accepts(unknown, f"press {i}") for i in range(3))
    assert not unknown.allowed_tokens(unknown.start_state, remaining_steps=4)
    mirror["option_buttons"] = ["button1", "button2", "button0"]
    measured = grounded()
    assert [accepts(measured, f"press {i}") for i in range(3)] == [True, False, False]


def test_holdem_uses_observed_deal_and_not_output(runtime, tmp_path):
    entities = tuple(f"card{i}" for i in range(7)) + ("mat",)
    scene = [{"class": "PlaceMat", "name": "mat"}]
    for i, rank in enumerate(("4", "king", "3", "queen", "ace", "10", "3")):
        pos = [i / 10, 0, 0]
        scene.extend([dict(name=f"card_holder{i}", position=pos, **{"class": "CardHolder"}),
                      dict(name=entities[i], position=pos, value=rank,
                           suite="clubs" if i % 2 == 0 else "hearts", **{"class": "Poker"})])
    scene[-1]["suite"] = "diamonds"
    def grounded(mode):
        return ground_planning_facts("texas_holdem", "", {"components": scene[::-1]},
                                     entities, tmp_path, observation_mode=mode)[0]
    facts = grounded("metadata-assisted")
    assert [c["entity"] for c in facts["poker_selection"]["cards"]] == list(entities[:-1])
    dfa = policy(runtime, entities=entities, task="texas_holdem", planning_facts=facts)
    assert accepts(dfa, "pick 2", "place 7", "pick 6", "place 7")
    assert not accepts(dfa, "pick 1", "place 7", "pick 6", "place 7")
    assert "poker_selection" not in grounded("visual")
    scene[-1]["face_down"] = True
    assert "poker_selection" not in grounded("metadata-assisted")


def test_generic_cooking_from_command(runtime):
    entities = ("plate", "tomato", "egg", "eggplant", "counter")
    dfa = policy(runtime, task="cook_dishes", entities=entities,
                 instruction="Put the tomatoes and eggs on the plate.")
    assert accepts(dfa, "pick 2", "place 0", "pick 1", "place 0")
    assert not accepts(dfa, "pick 1", "place 0", "pick 3", "place 0")
    assert not accepts(dfa, "pick 1", "place 4", "pick 2", "place 0")
    # Same grammar, different command. The first request must retain its binding.
    other = policy(runtime, task="cook_dishes", entities=entities,
                   instruction="Plate the tomato and eggplant.")
    assert accepts(other, "pick 1", "place 0", "pick 3", "place 0")
    assert not accepts(other, "pick 1", "place 0", "pick 2", "place 0")
    assert accepts(dfa, "pick 1", "place 0", "pick 2", "place 0")


def test_default_sequences_are_bound_by_task_and_interface(runtime):
    compact = policy(runtime, task="select_toy", planning_interface="compact")
    full = policy(runtime, task="select_toy", planning_interface="full")
    override = policy(runtime, task="select_toy", task_skill_sequence=("press",))
    short = ("pick 0", "place 1")
    long = ("pick 0", "lift", "place 1")
    assert accepts(compact, *short) and not accepts(compact, *long)
    assert accepts(full, *long) and not accepts(full, *short)
    assert not accepts(full, *long, "press 2")
    assert accepts(override, "press 2") and not accepts(override, *long)
    assert not accepts(compact, "press 2")
