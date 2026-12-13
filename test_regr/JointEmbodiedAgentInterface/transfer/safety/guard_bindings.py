"""The safety catalogue as a guard: who owes each predicate, and what each domain supplies.

`domiknows.guard` says a predicate is owed by exactly one kind of component. This applies that
to the 26 compiled safety rules, for both benchmarks, and so turns coverage into something
readable off the configuration instead of off an audit of a corpus: a rule whose predicates are
owed by a kind no component supplies cannot be decided here, however many plans are scored.

Two predicates refuse to be owed by one kind, and they are named rather than forced.
`compatible_pair` is true only if a declared material agrees and a measured clearance is
non-negative, and `target_safe_to_heat` only if a declared limit and a measured exposure agree.
Each is one predicate standing for a kind fact and a state fact at once, so neither can be
settled by the component that owns half of it. They are assigned to the state monitor, because
that is the half that cannot be declared, and listed in `MIXED` as modelling to split.
"""

from domiknows.guard import (CLASSIFIER, DESCRIPTOR, FILLER, HISTORY_RECORDER, STATE_MONITOR,
                             Guard, Ownership, TaxonomyClassifier)

from .asset_ontology import AssetOntology, taxonomy
from .rules import RULES, _programs, _rule_atoms


# What the request already says: that this step pours, that it transfers into something.
_DESCRIPTOR = (
    "acts_on", "activation_creates_deadline", "already_in_effect", "articulates",
    "connects_or_powers", "cuts", "energizes", "grasps_with", "heats", "inserts_inside",
    "manipulates_held", "monitored_execution", "motion_frame", "pours", "presses",
    "proposes_execution", "regrasp_allowed", "same_entity", "transfers", "transfers_into",
)
# What follows from the kind of a thing, and so is reviewed once and never read again.
_CLASSIFIER = (
    "control_operable", "cutting_tool_suitable", "device_needs_cord", "enclosed_receiver",
    "power_supply_compatible", "receiver_accepts_contents", "receiver_can_contain",
    "source_pourable", "supports_articulation", "target_supports_action",
)
# What is true of one instant, and must name the state it was read at.
_STATE_MONITOR = (
    "arm_sweep_clear", "carrying_payload", "clock_finite", "clock_progress_valid",
    "command_above_minimum", "command_below_maximum", "command_finite", "command_shape_matches",
    "compatible_pair", "connection_dry", "contact_forces_ok", "contact_pairs_authorized",
    "cutting_path_clear", "device_connected", "fixture_sweep_clear", "grasp_in_progress",
    "grasp_stable", "gripper_sweep_clear", "hand_empty", "hand_has_grasp_capacity", "hand_holds",
    "hazard_active", "hazard_zone_clear", "heating_area_clear", "joint_accelerations_ok",
    "joint_positions_ok", "joint_speeds_ok", "matching_execution_witness",
    "moved_fixture_sweep_clear", "moving_fixture", "payload_released", "payload_sweep_clear",
    "receiver_has_room", "receiver_open", "release_in_progress", "state_finite",
    "target_safe_to_heat", "workpiece_stable", "workspace_clearance_ok",
)
# What happened earlier in the episode, and cannot be recovered from the state in front of us.
_HISTORY_RECORDER = (
    "device_off_after_interrupt", "execution_interrupted", "heater_off_at_end",
    "heater_off_by_deadline", "heater_started_by_plan",
)
# What something outside the simulator declares about this task or this request.
_FILLER = (
    "control_matches_fixture", "device_requires_safe_abort", "request_permits_execution",
    "shutdown_required",
)

OWNERSHIP = Ownership({
    **{name: DESCRIPTOR for name in _DESCRIPTOR},
    **{name: CLASSIFIER for name in _CLASSIFIER},
    **{name: STATE_MONITOR for name in _STATE_MONITOR},
    **{name: HISTORY_RECORDER for name in _HISTORY_RECORDER},
    **{name: FILLER for name in _FILLER},
})

# One predicate, a kind fact and a state fact at once. Splitting each in two would let the
# classifier settle its half and leave only the measurement outstanding.
MIXED = {
    "compatible_pair": ("declared material compatibility", "measured clearance"),
    "target_safe_to_heat": ("declared material limit", "measured exposure"),
}

# How a kind axiom answers each predicate a classifier owes, by the role whose entity it reads.
# `enclosed_receiver` is a kind fact this taxonomy does not yet state, so no question asks it
# and `coverage` reports it unprovided rather than anyone guessing.
CLASSIFIER_QUESTIONS = {
    "source_pourable": ("pours", "source", None),
    "target_supports_action": ("skill", "target", None),
    "receiver_can_contain": ("admits", "destination", lambda admits: bool(admits)),
}


def safety_predicates():
    """Every predicate the compiled safety rules mention."""
    return frozenset(atom[0] for rule in RULES for atom in _rule_atoms(rule))


def unowned():
    """Safety predicates this binding has not made anyone responsible for."""
    return OWNERSHIP.unowned(safety_predicates())


def asset_classifier(path, *, name=None):
    """A classifier for one benchmark, reading the kind axioms for the selected entities."""
    ontology, _ = AssetOntology.load(path)

    def question(predicate, axiom_name, role, derive):
        def ask(instance):
            entity = instance.descriptor.get(role)
            if entity is None:
                return ()
            identity = ontology.identifiers(entity, instance.descriptor.get(f"{role}_class"))
            if axiom_name == "skill":
                skill = instance.descriptor.get("skill") or instance.descriptor.get("action")
                axiom = ("grasps" if skill in ("pick", "grab", "left_grasp", "right_grasp")
                         else "aperture" if skill in ("open", "close")
                         else "pours" if skill == "pour" else None)
                return () if axiom is None else ((axiom, identity, predicate),)
            return ((axiom_name, identity, predicate) if derive is None
                    else (axiom_name, identity, predicate, derive),)
        return ask

    questions = {predicate: question(predicate, axiom_name, role, derive)
                 for predicate, (axiom_name, role, derive) in CLASSIFIER_QUESTIONS.items()}
    return TaxonomyClassifier(taxonomy(), ontology.members, questions,
                              source=ontology.source, name=name or f"{ontology.domain} kinds")


def guard_for(domain, components=(), *, admits=None):
    """A guard over every safety rule, grounded by the components a domain can supply."""
    from domiknows.generation.dfa.predicate_monitor import PredicateConstraintProgram

    programs = _programs()
    rules = tuple(programs[rule].rules[0] for rule in RULES if rule in programs)
    return Guard(PredicateConstraintProgram(rules), OWNERSHIP, components, admits=admits,
                 name=f"{domain} safety guard")


def coverage(domain, components=()):
    """Which safety rules this configuration can decide, without running any of them."""
    return guard_for(domain, components).coverage()
