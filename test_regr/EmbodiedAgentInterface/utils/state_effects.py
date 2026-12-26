"""Declarative effects of EAI's abstract action model.

A result predicate names the truth of the bound fact after an action. Positive
literals establish facts; negative literals remove facts. Unmentioned facts
persist. Runtime binds entities and relation instances, then executes these
ordinary DomiKnowS implications; no action-name switch chooses the effects.
"""

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from domiknows.graph import Concept, Graph
from domiknows.embodiedAgent.effects import declare_effects, compile_effects

# Each entry binds two sets of fact names. Only the consequence of the
# reversible rule assigns their signs. Explicit negative facts are distinct
# from removing a positive fact, especially for closed and switched-off states.
REVERSIBLE_STATES = MappingProxyType({
    "open": (("open", "not_closed"), ("closed", "not_open")),
    "close": (("closed", "not_open"), ("open", "not_closed")),
    "turn_on": (("on",), ("off", "not_on")),
    "turn_off": (("off", "not_on"), ("on",)),
    "freeze": (("frozen",), ("not_frozen",)),
    "unfreeze": (("not_frozen",), ("frozen",)),
    "plugin": (("plugged_in",), ("not_plugged_in", "plugged_out")),
    "plugout": (("not_plugged_in",), ("plugged_in",)),
})
POSTURES = MappingProxyType({"sit": "sitting", "lie": "lying"})
SINGLE_STATES = MappingProxyType({"slice": "sliced", "soak": "soaked", "cook": "cooked", "touch": "touch"})

INPUTS = (
    "argument_supplied",
    "source_exists",
    "grasp_action",
    "placement_action",
    "release_action",
    "placement_nextto",
    "placement_ontop",
    "compound_nextto",
    "clean_action",
    "wash_action",
    "reversible_action",
    "single_state_action",
    "posture_action",
    "pour_action",
    "walk_action",
    "look_action",
)
RESULTS = (
    "selected_hand_contents",
    "held_argument",
    "negative_spatial_goal",
    "positive_spatial_goal",
    "previous_placement",
    "placement",
    "negative_placement",
    "touching",
    "nextto",
    "source_hand_contents",
    "released",
    "floor_goal",
    "clean",
    "not_dusty",
    "not_stained",
    "dusty",
    "stained",
    "washed",
    "rinsed",
    "established_effects",
    "incompatible_effects",
    "declared_state_effect",
    "requested_posture",
    "poured_inside",
    "near_object",
    "near_character",
    "character_inside",
    "character_nextto",
    "facing",
    "character_ontop",
)


@dataclass(frozen=True)
class EffectGraph:
    graph: object
    inputs: dict
    results: dict


def build_state_effect_graph(*, include_legacy=True):
    with Graph("eai_state_effects") as graph:
        transition = Concept(name="action_transition")
        inputs = {name: transition(name="observed__" + name) for name in INPUTS}
        results = {name: transition(name="result__" + name) for name in RESULTS}
        # Each row binds a guard to signed writes. Several rows can fire at once.
        arg = "argument_supplied"
        place = ("placement_action", arg, "source_exists")
        schemas = {
            "grasp_effects": (
                (("grasp_action", arg), ("!selected_hand_contents", "held_argument",
                                        "negative_spatial_goal", "!positive_spatial_goal")),),
            "placement_effects": (
                (place, ("placement", "!negative_placement", "!source_hand_contents")),
                ((*place, "!placement_nextto"), ("!previous_placement",)),
                ((*place, "placement_ontop"), ("touching",)),
                ((*place, "compound_nextto"), ("nextto",))),
            "release_effects": (
                (("release_action", "source_exists"), ("released", "floor_goal", "!source_hand_contents")),),
            "signed_state_effects": (
                (("clean_action", arg), ("clean", "not_dusty", "not_stained", "!dusty", "!stained")),
                (("wash_action", arg), ("washed", "rinsed")),
                (("reversible_action", arg), ("established_effects", "!incompatible_effects")),
                (("single_state_action", arg), ("declared_state_effect",))),
            "pouring_effects": (
                (("pour_action", arg, "source_exists"), ("poured_inside",)),),
            "agent_effects": (
                (("walk_action", arg), ("near_object", "near_character", "character_inside", "character_nextto")),
                (("look_action", arg), ("facing",)),
                (("posture_action", arg), ("requested_posture", "character_ontop"))),
        }
        if include_legacy:
            schemas["legacy_unbound_placement"] = (
                (("placement_action", arg, "!source_exists"), ("placement",)),)
        declare_effects(inputs, results, schemas)
    return EffectGraph(graph, inputs, results)


def compile_state_effects(bundle):
    return compile_effects(bundle.graph, bundle.inputs, bundle.results)


@lru_cache(maxsize=2)
def state_effect_program(*, include_legacy=True):
    """Observed policies never compile the legacy placeholder placement."""
    return compile_state_effects(build_state_effect_graph(include_legacy=include_legacy))
