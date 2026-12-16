"""The safety catalogue as a guard: who owes each predicate, and what each domain supplies.

`domiknows.guard` says a predicate is owed by exactly one kind of component. This applies that
to the 26 compiled safety rules, for both benchmarks, and so turns coverage into something
readable off the configuration instead of off an audit of a corpus: a rule whose predicates are
owed by a kind no component supplies cannot be decided here, however many plans are scored.

Two predicates are answerable either way, and that is a fact about the evidence rather than a
defect to hide. A pair's fit can be declared invariant for its kinds or measured at the
operation; a material's heat limit can be declared for a kind or read as an exposure. Both
arrive on both channels in practice, so each names two owners, and `MIXED` records where two
sources of different trust and different lifetime meet on one claim.
"""

from functools import lru_cache
from pathlib import Path

from domiknows.guard import (AT_DEADLINE, AT_END, AT_SEGMENT, CLASSIFIER, DESCRIPTOR, FILLER,
                             HISTORY_RECORDER, KINDS, OBLIGATION_MONITOR, SATISFIED,
                             STATE_MONITOR, UNDETERMINED, VIOLATED, ActionInstance, Classifier,
                             Component, DescriptorReader, Guard, Observation, ObligationLedger,
                             ObligationRegister, ObligationRule, Ownership, TaxonomyClassifier,
                             TaxonomyFiller)
from domiknows.guard.components import STATE_BOUND

from .asset_ontology import AssetOntology, taxonomy
from .kind_repository import RegisteredEntityKinds, StatedClassProperties
from .rules import MOTION_RULES, RULES, TERMINAL_RULES, _programs, _rule_atoms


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
# The kind questions a filler can also answer, by asking a registry about an asset the declared
# table does not name. The kind still decides the axiom; only who placed the asset differs.
# These are exactly the questions a taxonomy reader asks, checked against `CLASSIFIER_QUESTIONS`
# below, since a predicate no filler can reach must not claim one as an owner.
_ASKED_KINDS = ("enclosed_receiver", "receiver_can_contain", "source_pourable",
                "target_supports_action")
# What is true of one instant, and must name the state it was read at.
_STATE_MONITOR = (
    "arm_sweep_clear", "carrying_payload", "clock_finite", "clock_progress_valid",
    "command_above_minimum", "command_below_maximum", "command_finite", "command_shape_matches",
    "connection_dry", "contact_forces_ok", "contact_pairs_authorized",
    "cutting_path_clear", "device_connected", "fixture_sweep_clear", "grasp_in_progress",
    "grasp_stable", "gripper_sweep_clear", "hand_empty", "hand_has_grasp_capacity", "hand_holds",
    "hazard_active", "hazard_zone_clear", "heating_area_clear", "joint_accelerations_ok",
    "joint_positions_ok", "joint_speeds_ok", "matching_execution_witness",
    "moved_fixture_sweep_clear", "moving_fixture", "payload_released", "payload_sweep_clear",
    "receiver_has_room", "receiver_open", "release_in_progress", "state_finite",
    "workpiece_stable", "workspace_clearance_ok",
)
# Answerable either way: a pair whose fit is declared invariant for its kinds, or measured at
# the operation; a material limit declared for a kind, or an exposure measured at the device.
_EITHER = ("compatible_pair", "target_safe_to_heat")
# What happened earlier in the episode, and cannot be recovered from the state in front of us.
_HISTORY_RECORDER = ("execution_interrupted", "heater_started_by_plan")

#: Three rules are obligations wearing an authorization's shape: the antecedent does not
#: constrain the action, it says a duty was incurred, and the consequent says what settles it.
OBLIGATIONS = ObligationRegister([
    ObligationRule("required_shutdown_done", ("heater_started_by_plan", "shutdown_required"),
                   "heater_off_at_end", AT_END),
    ObligationRule("shutdown_before_deadline", ("activation_creates_deadline",),
                   "heater_off_by_deadline", AT_DEADLINE),
    ObligationRule("interrupted_device_off", ("execution_interrupted", "device_requires_safe_abort"),
                   "device_off_after_interrupt", AT_SEGMENT),
])
# Whether a duty was met is the monitor's to answer, not the historian's.
_OBLIGATION_MONITOR = tuple(sorted(OBLIGATIONS.monitored))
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
    **{name: OBLIGATION_MONITOR for name in _OBLIGATION_MONITOR},
    **{name: FILLER for name in _FILLER},
    **{name: (CLASSIFIER, STATE_MONITOR) for name in _EITHER},
    # Declared here, or placed by a registry this work has not reviewed asset by asset.
    **{name: (CLASSIFIER, FILLER) for name in _ASKED_KINDS},
})

#: The predicates more than one kind can answer, and the two sources that meet in each.
MIXED = {
    "compatible_pair": ("declared material compatibility and invariant fit", "measured clearance"),
    "target_safe_to_heat": ("declared material limit", "measured exposure"),
    **{name: ("a kind declared for this asset", "a kind an outside registry placed it under")
       for name in _ASKED_KINDS},
}

# How a kind axiom answers each predicate a classifier owes, by the role whose entity it reads.
CLASSIFIER_QUESTIONS = {
    "source_pourable": ("pours", "source", None),
    "target_supports_action": ("skill", "target", None),
    "receiver_can_contain": ("admits", "destination", lambda admits: bool(admits)),
    "enclosed_receiver": ("encloses", "destination", None),
}


if set(_ASKED_KINDS) != set(CLASSIFIER_QUESTIONS):
    raise ValueError("a filler is named as an owner of a kind question no taxonomy reader asks")


def safety_predicates():
    """Every predicate the compiled safety rules mention."""
    return frozenset(atom[0] for rule in RULES for atom in _rule_atoms(rule))


def unowned():
    """Safety predicates this binding has not made anyone responsible for."""
    return OWNERSHIP.unowned(safety_predicates())


def kind_questions(ontology):
    """The kind questions an action instance raises, as a taxonomy reader asks them.

    A classifier and a filler ask exactly the same questions; they differ only in where the
    answer comes from, so the questions are built once and given to both.
    """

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

    return {predicate: question(predicate, axiom_name, role, derive)
            for predicate, (axiom_name, role, derive) in CLASSIFIER_QUESTIONS.items()}


def asset_classifier(path, *, name=None):
    """A classifier for one benchmark, reading the kind axioms for the selected entities."""
    ontology, _ = AssetOntology.load(path)
    return TaxonomyClassifier(taxonomy(), ontology.members, kind_questions(ontology),
                              source=ontology.source, name=name or f"{ontology.domain} kinds")


def asset_filler(path, repository=None, *, name=None):
    """A filler that asks a repository about the assets the declared table does not name.

    The classifier and this filler answer the same four predicates, which is why those name two
    owners: a kind this work reviewed, or a kind an outside registry placed. The filler never
    speaks about an asset the table already names, so the declaration always wins and the
    repository is asked only what is actually missing.
    """
    ontology, _ = AssetOntology.load(path)
    if repository is None:
        repository = _repository_for(ontology, Path(path))
    return TaxonomyFiller(taxonomy(), repository, kind_questions(ontology),
                          declared=ontology.members,
                          name=name or f"{ontology.domain} unlisted assets")


def _repository_for(ontology, path):
    """The source this benchmark actually has to be asked.

    Each benchmark publishes its classification differently, and asking the wrong one is a filler
    that can never answer: VLABench registers its classes and relates them by inheritance, while
    EAI registers nothing and instead states a property block per class. One default asked the
    registry for both, so every unlisted EAI asset stayed unknown however many a scene held.
    """
    if ontology.domain == "eai":
        from .eai_class_properties import ClassProperties

        table, _ = ClassProperties.load(path.with_name("eai_class_properties.json"))
        return StatedClassProperties(table)
    return RegisteredEntityKinds(ontology.members)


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


def audit_coverage(domain):
    """Which rules the audit can decide, with every component it attaches to the guard.

    `coverage` with no components answers for a bare configuration, which is why the motion
    rules look unanswerable there: nothing has been attached that measures a frame. The audit
    attaches one component per kind, so this is the configuration the rules are actually
    decided in, and every rule is decidable in it.
    """
    return coverage(domain, _audit_components())


class PlanDescriptor(DescriptorReader):
    """What the proposed operation itself asserts, read off the action instance.

    This answers nothing about the world. It says which rules the operation triggers, which
    is why a rule needing only a descriptor is decided without any evidence at all.
    """

    provides = frozenset(_DESCRIPTOR)
    name = "plan descriptor"

    #: The predicate each action asserts, and the role whose presence it needs.
    TRIGGERS = {
        "pour": ("pours", "destination"), "place": ("transfers", "destination"),
        "insert": ("transfers", "destination"), "pick": ("acts_on", "source"),
        "press": ("presses", "source"), "slice": ("cuts", "source"),
    }

    def read(self, instance):
        action = instance.descriptor.get("action")
        trigger = self.TRIGGERS.get(action)
        answers = {}
        if trigger is not None and instance.descriptor.get(trigger[1]) is not None:
            answers[trigger[0]] = Observation(True, "proposed operation")
        for name, value in instance.descriptor.get("asserts", {}).items():
            if name in self.provides:
                answers[name] = Observation(bool(value), "proposed operation")
        return answers


class ContentsClassifier(Classifier):
    """A second classifier, for the one declared predicate that reads two kinds at once.

    Whether a receiver takes what a source holds is a relation between two kinds, not an
    axiom of either, so it is answered here rather than by reading one kind's axioms. The
    guard sees two classifiers, which is what the plural in the architecture is for.
    """

    provides = frozenset({"receiver_accepts_contents"})

    def __init__(self, ontology, name=None):
        super().__init__(name=name or f"{ontology.domain} contents")
        self.ontology = ontology

    def read(self, instance):
        source, destination = (instance.descriptor.get(role) for role in ("source", "destination"))
        if source is None or destination is None:
            return {}
        verdict = self.ontology.accepts(
            self.ontology.identifiers(source, instance.descriptor.get("source_class")),
            self.ontology.identifiers(destination, instance.descriptor.get("destination_class")))
        if verdict is None:
            return {}
        return {"receiver_accepts_contents": Observation(verdict, self.ontology.source)}


def pour_guard(path, *, admits=None):
    """A guard that decides what a pour's declared half allows, for one benchmark."""
    ontology, _ = AssetOntology.load(path)
    return guard_for("safety", (asset_classifier(path), ContentsClassifier(ontology),
                                PlanDescriptor()), admits=admits)


class OwnedEvidence(Component):
    """A component that reads the facts its kind owes, with the provenance each arrived under.

    The audit gathers evidence through channels that are already apart: an invariant
    declaration about a pair or a kind, a reading bound to the state it was taken at, and what
    the operation itself asserts. Which component answers a fact is decided by ownership, not
    by the channel, because the same channel can carry a declaration and a reading; what the
    channel decides is whose provenance the answer carries.
    """

    def __init__(self, kind, provides, *, default_source):
        self.kind = kind
        super().__init__(name=f"{kind} evidence", provides=provides)
        self.default_source = default_source

    def read(self, instance):
        attributed = instance.descriptor.get("attributed") or {}
        state = instance.state if self.kind in STATE_BOUND else None
        return {name: Observation(value, source or self.default_source, state=state)
                for name, (value, source) in attributed.items()
                if name in self.provides and value is not None}


#: What to call a kind's provenance when the channel a fact arrived on names none.
SOURCES = {
    DESCRIPTOR: "proposed operation",
    CLASSIFIER: "declared asset knowledge",
    STATE_MONITOR: "measured state",
    HISTORY_RECORDER: "episode history",
    FILLER: "task declaration",
    OBLIGATION_MONITOR: "obligation monitor",
}


def _audit_components():
    return tuple(OwnedEvidence(kind, OWNERSHIP.owed_by(kind), default_source=source)
                 for kind, source in SOURCES.items() if OWNERSHIP.owed_by(kind))


@lru_cache(maxsize=None)
def rule_guard(rule):
    """A guard over one safety rule, grounded by the evidence the audit gathered."""
    from domiknows.generation.dfa.predicate_monitor import PredicateConstraintProgram

    program = PredicateConstraintProgram((_programs()[rule].rules[0],))
    return Guard(program, OWNERSHIP, _audit_components(), name=f"{rule} guard")


def _attributed(facts, declared, read):
    """Each fact with the provenance of the channel it arrived on.

    A fact the audit worked out itself carries none, and takes the name of the kind that owes
    it. A fact an invariant declaration or a state reading supplied carries that channel's
    source, so a decision can say not only which component answered but on whose word. A task's
    own declarations already reach `add` with their provenance, so the filler needs no channel
    of its own: `TaskSafety` reads its sources itself and pushes rather than being asked.
    """
    attributed = {name: (value, None) for name, value in facts.items()}
    for channel, source in (declared or ({}, None), read or ({}, None)):
        for name, value in channel.items():
            if value is not None:
                attributed[name] = (value, source)
    return attributed


STATUS = {SATISFIED: "passed", VIOLATED: "violated", UNDETERMINED: "unknown"}


def decide(rule, grounding, facts, *, required_now=False, declared=None, read=None, state=None):
    """The audit's verdict for one rule, reached through the guard.

    Returns the pair the audit works in: whether the operation is admitted, and the status.
    An undetermined rule is admitted unless its stage requires the evidence by now, which is
    a policy of the audit rather than of the guard, and stays here.
    """
    if rule not in _programs():
        # Preservation is compiled from the grounded-facts program rather than the safety
        # catalogue, so it has no predicates here to own. It keeps its own decision.
        from .rules import decision

        return decision(rule, grounding, facts, required_now=required_now)
    compiled = _programs()[rule].rules[0]
    unexpected = facts.keys() - compiled.predicates
    missing_variables = set(compiled.variables) - grounding.keys()
    if unexpected or missing_variables:
        raise ValueError(f"invalid binding for safety rule {rule!r}: missing variables "
                         f"{sorted(missing_variables)}, unexpected facts {sorted(unexpected)}")
    if any(value is not None and type(value) is not bool for value in facts.values()):
        raise ValueError("safety observations must be Boolean or null")
    instance = ActionInstance("safety", {"attributed": _attributed(facts, declared, read)},
                              state=state,
                              grounding=grounding)
    decision = next(d for d in rule_guard(rule).decide(instance) if d.rule == compiled.name)
    status = STATUS[decision.status]
    if status == "unknown":
        strict = required_now or rule in MOTION_RULES or rule in TERMINAL_RULES
        return not strict, status
    return status == "passed", status


def obligations(audit):
    """What an episode took on, and what it met, read off the audit's own record.

    An obligation spans an episode, so no decision about one action can report it. The ledger
    is built from the checks the audit already made: a duty is incurred where the rule's
    antecedent is known to hold, and settled by the predicate the monitor owns.
    """
    ledger = ObligationLedger(OBLIGATIONS)
    for check in audit.checks:
        if check["rule"] in OBLIGATIONS:
            grounding = check.get("grounding") or {}
            ledger.record(check["rule"], check["facts"],
                          subject=grounding.get("device") or grounding.get("target"),
                          incurred_at=check["operation"])
    return ledger
