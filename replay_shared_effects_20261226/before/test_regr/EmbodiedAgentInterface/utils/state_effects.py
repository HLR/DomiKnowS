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
from domiknows.graph.logicalConstrain import ifL, andL, notL
from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding,
    compile_predicate_constraints,
)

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
        observed = lambda name: inputs[name]("transition")
        after = lambda name: results[name]("transition")
        grasp = andL(observed("grasp_action"), observed("argument_supplied"))
        place = andL(
            observed("placement_action"), observed("argument_supplied"), observed("source_exists")
        )
        release = andL(observed("release_action"), observed("source_exists"))

        # A grasp replaces this hand's contents and records requested negative spatial facts.
        ifL(
            grasp,
            andL(
                notL(after("selected_hand_contents")),
                after("held_argument"),
                after("negative_spatial_goal"),
                notL(after("positive_spatial_goal")),
            ),
            name="grasp_effects",
        )
        # Placement establishes its relation, clears its negation, and releases the source.
        ifL(
            place,
            andL(
                after("placement"),
                notL(after("negative_placement")),
                notL(after("source_hand_contents")),
            ),
            name="placement_effects",
        )
        ifL(
            andL(place, notL(observed("placement_nextto"))),
            notL(after("previous_placement")),
            name="placement_replaces_location",
        )
        ifL(
            andL(place, observed("placement_ontop")),
            after("touching"),
            name="placement_on_top_touches",
        )
        ifL(
            andL(place, observed("compound_nextto")),
            after("nextto"),
            name="compound_placement_nextto",
        )
        if include_legacy:
            # This placeholder belongs to legacy abstract reward simulation only.
            ifL(
                andL(
                    observed("placement_action"),
                    observed("argument_supplied"),
                    notL(observed("source_exists")),
                ),
                after("placement"),
                name="legacy_unbound_placement",
            )
        ifL(
            release,
            andL(after("released"), after("floor_goal"), notL(after("source_hand_contents"))),
            name="release_effects",
        )

        # Cleaning removes dirt; washing and rinsing additionally establish both outcomes.
        ifL(
            andL(observed("clean_action"), observed("argument_supplied")),
            andL(
                after("clean"),
                after("not_dusty"),
                after("not_stained"),
                notL(after("dusty")),
                notL(after("stained")),
            ),
            name="cleaning_effects",
        )
        ifL(
            andL(observed("wash_action"), observed("argument_supplied")),
            andL(after("washed"), after("rinsed")),
            name="washing_effects",
        )
        ifL(
            andL(observed("reversible_action"), observed("argument_supplied")),
            andL(after("established_effects"), notL(after("incompatible_effects"))),
            name="effect__reversible_transition",
        )
        ifL(
            andL(observed("single_state_action"), observed("argument_supplied")),
            after("declared_state_effect"),
            name="effect__single_state",
        )
        ifL(
            andL(observed("pour_action"), observed("argument_supplied"), observed("source_exists")),
            after("poured_inside"),
            name="pouring_effects",
        )
        ifL(
            andL(observed("walk_action"), observed("argument_supplied")),
            andL(
                after("near_object"),
                after("near_character"),
                after("character_inside"),
                after("character_nextto"),
            ),
            name="navigation_effects",
        )
        ifL(
            andL(observed("look_action"), observed("argument_supplied")),
            after("facing"),
            name="looking_effects",
        )
        ifL(
            andL(observed("posture_action"), observed("argument_supplied")),
            andL(after("requested_posture"), after("character_ontop")),
            name="effect__posture",
        )
    return EffectGraph(graph, inputs, results)


def compile_state_effects(bundle):
    bindings = [
        PredicateBinding(concept, "input:" + name, "transition")
        for name, concept in bundle.inputs.items()
    ]
    bindings.extend(
        PredicateBinding(concept, "result:" + name, "transition")
        for name, concept in bundle.results.items()
    )
    return compile_predicate_constraints(bundle.graph, bindings)


@lru_cache(maxsize=2)
def state_effect_program(*, include_legacy=True):
    """Observed policies never compile the legacy placeholder placement."""
    return compile_state_effects(build_state_effect_graph(include_legacy=include_legacy))
