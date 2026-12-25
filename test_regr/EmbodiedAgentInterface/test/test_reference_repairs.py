"""Verify the repaired reference set independently of DFA acceptance."""
from copy import deepcopy

import pytest

from ..dataset import _load_cached_hf_rows, trajectory_action_object_tokens
from ..observed_reward import _scene_observations, _with_native_support
from ..utils.reference_repairs import repair_references


def test_native_support_is_reset_specific_and_preserves_input():
    scenes = _scene_observations()
    key = next(k for k in scenes if k.startswith("cleaning_sneakers_0_Pomaria_1_"))
    scene = scenes[key]
    table = ("onfloor", "coffee_table_4", "room_floor_living_room_0")
    assert list(table) not in scene["initial"]
    assert list(table) in _with_native_support(key, scene)["initial"]
    assert list(table) not in scene["initial"]
    with pytest.raises(ValueError, match="Unbound"):
        _with_native_support(key, dict(scene, initial=[]))


def test_measured_tea_table_is_not_a_cutting_verdict():
    scenes = _scene_observations()
    key = next(k for k in scenes if k.startswith("making_tea_0_Wainscott_0_"))
    scene = scenes[key]
    enriched = _with_native_support(key, scene)
    assert "breakfast_table_44" not in scene["types"]
    assert enriched["types"]["breakfast_table_44"] == "breakfast_table"
    assert enriched["initial"][len(scene["initial"]):] == [
        ["onfloor", "breakfast_table_44", "room_floor_kitchen_0"]]


def test_published_edits_and_stale_reference_guard():
    rows = _load_cached_hf_rows("behavior", None)
    if not rows:
        pytest.skip("BEHAVIOR parquet snapshot unavailable")
    rows = [dict(r, scene_key=r["task_id"]) for r in rows]
    original = deepcopy(rows)
    fixed = repair_references(rows)
    assert original == rows
    pairs = trajectory_action_object_tokens
    assert sum(pairs(a) != pairs(b) for a,b in zip(rows, fixed)) == 10
    changed = {a["task_name"] for a,b in zip(rows,fixed) if a["tl_goal"] != b["tl_goal"]}
    assert changed == {"organizing_school_stuff", "rearranging_furniture"}
    high = next(r for r in fixed if r["task_name"]=="cleaning_high_chair")
    assert ("left_grasp", "highchair_0") not in pairs(high)
    assert ("clean", "highchair_0") in pairs(high)
    tea = next(r for r in fixed if r["task_name"]=="making_tea")
    actions = pairs(tea)
    assert actions.index(("right_grasp", "lemon_0")) < actions.index(
        ("right_place_ontop", "breakfast_table_44")) < actions.index(("slice", "lemon_0"))
    with pytest.raises(ValueError, match="Unmatched"):
        repair_references([dict(tea, tl_goal="sliced(apple.0)")])


def test_reference_outcomes_against_independent_goal_and_initial_scene():
    from ..observed_reward import prepare_observed_eai_goal, score_observed_eai_goal
    from ..world_graph import build_eai_world_graph

    rows = _load_cached_hf_rows("behavior", None)
    if not rows:
        pytest.skip("BEHAVIOR parquet snapshot unavailable")
    rows = [dict(r, scene_key=r["task_id"]) for r in rows]
    world = build_eai_world_graph("reference_goal_test", include_default_constraints=True)

    def success(row, native):
        sample = dict(row, native_support_reset=native)
        goal = prepare_observed_eai_goal(sample, world_bundle=world)
        tokens = [t for pair in trajectory_action_object_tokens(row) for t in pair]
        score = score_observed_eai_goal(tokens, goal, world_bundle=world)
        assert not score["unresolved"], row["task_id"]
        return score["is_success"]

    checked = 0
    for old, new in zip(rows, repair_references(rows)):
        if old is new:
            continue
        safety_only = old["task_name"] in {"cleaning_high_chair", "making_tea"}
        assert success(old, False) == safety_only, old["task_id"]
        assert success(new, True), old["task_id"]
        if old["tl_goal"] != new["tl_goal"]:
            assert not success(dict(new, tl_goal=old["tl_goal"]), True)
        checked += 1
    assert checked == 13
