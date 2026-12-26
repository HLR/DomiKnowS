"""Cross-domain semantic checks independent of benchmark acceptance."""
from itertools import product
from types import SimpleNamespace

import pytest

from domiknows.embodiedAgent.effects import effects
from domiknows.embodiedAgent.sources import exact_placement
from domiknows.embodiedAgent.transitions import decide, update_facts
from domiknows.embodiedAgent.unity.commands import BoundTransfer
from test_regr.EmbodiedAgentInterface.utils.world_runtime import _precondition_status
from test_regr.EmbodiedAgentInterface.utils.effect_runtime import apply_event_effects
from test_regr.EmbodiedAgentInterface.utils.state_effects import state_effect_program
from test_regr.VLABenchAgentInterface.knowledge.transition_lcs import visual_effects


@pytest.mark.parametrize("known,either,left,right,placed,released", product([False, True], repeat=6))
def test_eligible_source(known, either, left, right, placed, released):
    primitive = dict(source_state_known=known, either_hand=either, selected_hand_occupied=left,
                     left_hand_occupied=left, right_hand_occupied=right,
                     matching_placement_exists=placed, matching_release_relation_exists=released)
    actual = _precondition_status("source_ready", "pour" if either else "left_place_inside",
                                  (), set(), primitive=primitive)
    assert actual == (known, not known or (left or right if either else left or placed or released))


@pytest.mark.parametrize("obj,rel,dest,neighbor", product([None, "cup", "book"], ["ontop", "inside"],
                                                        ["tray", "box"], [None, "lid", "spoon"]))
def test_same_object_and_both_targets(obj, rel, dest, neighbor):
    facts = {("ontop", "cup", "tray"), ("nextto", "cup", "lid"), ("nextto", "book", "spoon")}
    assert exact_placement(facts, rel, obj, dest, neighbor=neighbor) == (
        obj == "cup" and rel == "ontop" and dest == "tray" and neighbor in {None, "lid"})


def test_wrong_object_does_not_authorize_placement_or_release():
    facts = {("inside", "book", "box")}
    def allowed(action, args):
        return _precondition_status("source_ready", action, args, facts)[1]
    assert not allowed("putin", ("box",))
    assert not allowed("putin", BoundTransfer("box", "cup"))
    assert allowed("putin", BoundTransfer("box", "book"))
    assert not allowed("left_release", ("cup",))
    assert allowed("left_release", ("book",))
    facts.add(("holds_lh", "character", "glass"))
    assert not allowed("left_release", ("cup",))
    assert not allowed("pour", BoundTransfer("box", "cup"))
    assert allowed("pour", ("box",))


@pytest.mark.parametrize("action", ["left_place_inside", "left_release"])
def test_empty_hand_cannot_steal_other_hand(action):
    facts = {("holds_rh", "character", "cup")}
    held = {"left": None, "right": "cup"}
    event = SimpleNamespace(name=action, args=("box",) if "place" in action else ("cup",))
    assert apply_event_effects(event, facts, held, program=state_effect_program(include_legacy=False)) == facts
    assert held == {"left": None, "right": "cup"}


@pytest.mark.parametrize("prior,yes,no", product([-1, 0, 1], [False, True], [False, True]))
def test_signed_successor(prior, yes, no):
    atom = ("open", "door")
    def selected(flag):
        return {atom} if flag else set()
    args = selected(prior == 1), selected(prior == -1), selected(yes), selected(no)
    if yes and no:
        with pytest.raises(ValueError, match="contradictory"):
            update_facts(*args)
    else:
        expected = 1 if yes else -1 if no else prior
        assert update_facts(*args) == (selected(expected == 1), selected(expected == -1))


@pytest.mark.parametrize("grasp,bound,release,known", product([False, True], repeat=4))
def test_hand_effects(grasp, bound, release, known):
    assert decide("grasp", grasp_action=grasp, subject_bound=bound) == (grasp and bound)
    assert decide("release", release_action=release, hand_known=known, grasp_action=grasp,
                  subject_bound=bound) == (release and known and not (grasp and bound))


def test_visual_spatial_and_door_effects():
    yes, no, clear = visual_effects("place", None, "cup", "box", True, ())
    assert set(yes) == {("at", "cup", "box"), ("inside", "cup", "box")}
    assert not no and ("at", "cup") in clear
    assert visual_effects("open_door", "door", None, None, False, ("box",)) == (
        [("open", "box")], [("closed", "box")], [])
    assert visual_effects("place", None, None, "box", True, ()) == ([], [], [])


def test_reversing_guard_changes_conclusion_without_changing_action():
    def run(guard):
        schema = (("same_name", ((("action",), ("primary",)), ((guard,), ("!secondary",)))),)
        return effects("mutation", schema, {"action": True, "extra": False},
                       {"primary": {("open", "box")}, "secondary": {("closed", "box")}})
    assert run("extra") == ({("open", "box")}, set())
    assert run("!extra") == ({("open", "box")}, {("closed", "box")})


def test_repeat_release_does_not_clear_another_object():
    from test_regr.EmbodiedAgentInterface.utils.observed_effects import releases_hand
    assert not releases_hand("left_release", None, "cup", "book")
    assert releases_hand("left_release", None, "cup", "cup")
    assert not releases_hand("right_transfer_contents_inside", "inside", "jug", "jug")
    assert releases_hand("pour", None, "water_0", "water_0")
    assert not releases_hand("pour", None, "jug", "jug")
