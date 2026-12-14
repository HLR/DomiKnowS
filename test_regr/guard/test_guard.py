"""The guard framework, with no domain attached."""

import pytest

from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, ifL
from domiknows.guard import (CLASSIFIER, STATE_MONITOR, ActionInstance, Classifier, Guard,
                             Observation, Ownership, RequestRejected, StateMonitor, Taxonomy,
                             TaxonomyClassifier)

OWNERSHIP = Ownership({"acts": CLASSIFIER, "target_admits": CLASSIFIER,
                       "target_reachable": STATE_MONITOR})


def program():
    with Graph("guard_probe") as graph:
        step = Concept(name="probe_step")
        bindings, concepts = [], {}
        for name in ("acts", "target_admits", "target_reachable"):
            concept = step(name=name)
            concepts[name] = concept
            bindings.append(PredicateBinding(concept, name, "probe"))
        ifL(concepts["acts"]("s"), andL(concepts["target_admits"]("s"), concepts["target_reachable"]("s")),
            name="probe__action_allowed")
    return compile_predicate_constraints(graph, bindings)


class Kinds(Classifier):
    provides = frozenset({"acts", "target_admits"})

    def __init__(self, admits):
        super().__init__(name="kinds")
        self.admits = admits

    def read(self, instance):
        return {"acts": Observation(True, "declared kinds"),
                "target_admits": Observation(self.admits, "declared kinds")}


class Reach(StateMonitor):
    provides = frozenset({"target_reachable"})

    def __init__(self, reachable):
        super().__init__(name="reach")
        self.reachable = reachable

    def read(self, instance):
        return {"target_reachable": Observation(self.reachable, "measured", state=instance.state)}


def guard(*components, admits=None):
    return Guard(program(), OWNERSHIP, components, admits=admits)


def instance(**descriptor):
    return ActionInstance("probe", descriptor, state="s0", grounding={"s": "step"})


def test_every_conjunct_answered_decides_the_rule():
    assert guard(Kinds(True), Reach(True)).decide(instance())[0].status == "satisfied"
    assert guard(Kinds(False), Reach(True)).decide(instance())[0].status == "violated"
    assert guard(Kinds(True), Reach(False)).decide(instance())[0].status == "violated"


def test_an_undetermined_rule_names_the_component_that_owes_it():
    decision = guard(Kinds(True)).decide(instance())[0]
    assert decision.status == "undetermined"
    assert decision.missing == (("target_reachable", (STATE_MONITOR,)),)
    assert decision.owed_by == (STATE_MONITOR,)
    # The classifier's answers are still credited, so provenance survives the gap.
    assert decision.sources == ("declared kinds",)


def test_a_classifier_alone_can_refuse_but_never_allow():
    # Both outcomes of the one conjunct a classifier owns, with the state monitor absent.
    assert guard(Kinds(False)).decide(instance())[0].status == "violated"
    assert guard(Kinds(True)).decide(instance())[0].status == "undetermined"


def test_coverage_reports_an_undecidable_configuration_without_running_it():
    (row,) = guard(Kinds(True)).coverage()
    assert row["needs"] == (CLASSIFIER, STATE_MONITOR)
    assert row["missing_kinds"] == (STATE_MONITOR,)
    assert row["unprovided"] == ("target_reachable",)
    assert row["decidable"] is False
    assert guard(Kinds(True), Reach(True)).coverage()[0]["decidable"] is True


def test_a_predicate_nothing_owes_is_reported_rather_than_assumed():
    thin = Guard(program(), Ownership({"acts": CLASSIFIER}), (Kinds(True),))
    assert thin.unowned() == frozenset({"target_admits", "target_reachable"})
    assert thin.coverage()[0]["unowned"] == ("target_admits", "target_reachable")


def test_a_state_monitor_must_bind_its_answer_to_the_state_it_read():
    class Loose(StateMonitor):
        provides = frozenset({"target_reachable"})
        def read(self, instance):
            return {"target_reachable": Observation(True, "measured")}

    with pytest.raises(ValueError, match="bind"):
        guard(Kinds(True), Loose()).decide(instance())


def test_a_classifier_may_not_bind_its_answer_to_a_state():
    class Dated(Classifier):
        provides = frozenset({"target_admits"})
        def read(self, instance):
            return {"target_admits": Observation(True, "declared", state=instance.state)}

    with pytest.raises(ValueError, match="may not bind"):
        guard(Dated()).decide(instance())


def test_a_component_may_not_answer_a_predicate_another_kind_owes():
    class Trespass(StateMonitor):
        provides = frozenset({"target_admits"})

    with pytest.raises(ValueError, match="owed by another kind"):
        guard(Trespass())


def test_components_that_disagree_are_refused_rather_than_ordered():
    class Second(Classifier):
        provides = frozenset({"target_admits"})
        def read(self, instance):
            return {"target_admits": Observation(False, "other")}

    with pytest.raises(ValueError, match="contradicts"):
        guard(Kinds(True), Second(), Reach(True)).decide(instance())


def test_an_instance_the_world_does_not_hold_is_rejected_before_the_rules():
    def admits(request):
        return None if request.descriptor.get("target") == "cup" else "target is not in the scene"

    allowed = guard(Kinds(True), Reach(True), admits=admits)
    assert allowed.decide(instance(target="cup"))[0].status == "satisfied"
    with pytest.raises(RequestRejected, match="not in the scene"):
        allowed.decide(instance(target="ghost"))


def test_a_taxonomy_classifier_answers_from_the_kind_of_a_thing():
    taxonomy = Taxonomy({"vessel": "thing", "rock": "thing"},
                        {"thing": {}, "vessel": {"admits": True}, "rock": {"admits": False}})
    classifier = TaxonomyClassifier(
        taxonomy, {"cup": "vessel", "stone": "rock"},
        {"acts": lambda request: (("admits", ("cup",), "acts"),),
         "target_admits": lambda request: (("admits", (request.descriptor["target"],), "target_admits"),)},
        source="declared kinds")
    decided = Guard(program(), OWNERSHIP, (classifier, Reach(True)))
    assert decided.decide(instance(target="cup"))[0].status == "satisfied"
    assert decided.decide(instance(target="stone"))[0].status == "violated"
    # An identifier the membership does not name leaves the predicate for the guard to attribute.
    undetermined = decided.decide(instance(target="driftwood"))[0]
    assert undetermined.status == "undetermined"
    assert undetermined.missing == (("target_admits", (CLASSIFIER,)),)


def test_a_filler_turns_an_unlisted_thing_from_an_unknown_into_a_question():
    """The classifier dead-ends on what it was never told; the filler goes and asks.

    What the repository answers is a placement in the taxonomy, not an affordance: the kind
    still decides the axiom, so an outside source can never assert something the declared
    taxonomy does not already say about that kind.
    """
    from domiknows.guard import FILLER, Repository, TaxonomyFiller

    taxonomy = Taxonomy({"vessel": "thing", "rock": "thing"},
                        {"thing": {}, "vessel": {"admits": True}, "rock": {"admits": False}})
    questions = {"acts": lambda request: (("admits", ("cup",), "acts"),),
                 "target_admits": lambda request: (
                     ("admits", (request.descriptor["target"],), "target_admits"),)}

    class Catalogue(Repository):
        name = "catalogue"
        source = "outside catalogue"

        def __init__(self):
            self.asked = []

        def lookup(self, *identifiers):
            self.asked.append(identifiers)
            return {"driftwood": "rock", "beaker": "vessel"}.get(identifiers[0])

    shared = Ownership({"acts": (CLASSIFIER, FILLER), "target_admits": (CLASSIFIER, FILLER),
                        "target_reachable": STATE_MONITOR})
    declared = {"cup": "vessel", "stone": "rock"}
    catalogue = Catalogue()
    classifier = TaxonomyClassifier(taxonomy, declared, questions, source="declared kinds")
    filler = TaxonomyFiller(taxonomy, catalogue, questions, declared=declared)
    assert filler.kind == FILLER

    decided = Guard(program(), shared, (classifier, filler, Reach(True)))
    # What the classifier could not place, the filler asks about and the catalogue answers.
    assert decided.decide(instance(target="driftwood"))[0].status == "violated"
    assert decided.decide(instance(target="beaker"))[0].status == "satisfied"
    # A reviewed asset is never asked about, so the declaration cannot be overridden from outside.
    assert decided.decide(instance(target="cup"))[0].status == "satisfied"
    assert ("cup",) not in catalogue.asked and ("stone",) not in catalogue.asked
    # What the catalogue does not hold stays unanswered, but is now a recorded question.
    still = decided.decide(instance(target="flotsam"))[0]
    assert still.status == "undetermined"
    assert still.missing == (("target_admits", (CLASSIFIER, FILLER)),)
    assert ("flotsam",) in filler.unanswered()
    # One identifier is asked once, however many times it comes up.
    before = len(catalogue.asked)
    decided.decide(instance(target="flotsam"))
    assert len(catalogue.asked) == before


def test_a_repository_cannot_introduce_a_kind_the_taxonomy_does_not_declare():
    from domiknows.guard import Repository, TaxonomyFiller

    taxonomy = Taxonomy({"vessel": "thing"}, {"thing": {}, "vessel": {"admits": True}})

    class Inventive(Repository):
        name = "inventive catalogue"
        source = "outside catalogue"

        def lookup(self, *identifiers):
            return "amphora"

    filler = TaxonomyFiller(taxonomy, Inventive(),
                            {"acts": lambda request: (("admits", ("urn",), "acts"),)})
    with pytest.raises(ValueError, match="not a declared kind"):
        filler.read(instance())


def test_a_filler_must_name_the_repository_it_speaks_for():
    from domiknows.guard import TaxonomyFiller

    taxonomy = Taxonomy({"vessel": "thing"}, {"thing": {}, "vessel": {"admits": True}})

    class Anonymous:
        name = "anonymous"
        source = None

        def lookup(self, *identifiers):
            return "vessel"

    with pytest.raises(ValueError, match="must name the provenance"):
        TaxonomyFiller(taxonomy, Anonymous(), {"acts": lambda request: ()})


def test_a_predicate_two_kinds_can_answer_is_satisfied_by_either():
    shared = Ownership({"acts": CLASSIFIER, "target_admits": (CLASSIFIER, STATE_MONITOR),
                        "target_reachable": STATE_MONITOR})

    class Measured(StateMonitor):
        provides = frozenset({"target_admits", "target_reachable"})

        def read(self, request):
            return {name: Observation(True, "measured", state=request.state)
                    for name in self.provides}

    class Declared(Classifier):
        provides = frozenset({"acts"})

        def read(self, request):
            return {"acts": Observation(True, "declared")}

    # The state monitor answers a predicate a classifier could also have answered.
    decided = Guard(program(), shared, (Declared(), Measured()))
    assert decided.decide(instance())[0].status == "satisfied"
    assert decided.coverage()[0]["decidable"] is True
    # With neither attached the predicate is reported as owed by both.
    thin = Guard(program(), shared, (Declared(),))
    assert ("target_admits", (CLASSIFIER, STATE_MONITOR)) in thin.decide(instance())[0].missing
    assert shared.shared() == {"target_admits": (CLASSIFIER, STATE_MONITOR)}


def test_an_obligation_is_incurred_only_when_its_antecedent_is_known_to_hold():
    from domiknows.guard import (AT_END, BREACHED, MET, OUTSTANDING, ObligationLedger,
                                 ObligationRegister, ObligationRule)

    register = ObligationRegister([
        ObligationRule("shutdown", ("started", "required"), "off_at_end", AT_END)])
    ledger = ObligationLedger(register)
    assert ledger.record("shutdown", {"started": True, "required": True,
                                      "off_at_end": True}).state == MET
    assert ledger.record("shutdown", {"started": True, "required": True,
                                      "off_at_end": False}).state == BREACHED
    # Known to be owed, not yet known to be met: the duty stands.
    assert ledger.record("shutdown", {"started": True, "required": True}).state == OUTSTANDING
    # Not known to be owed at all, which is a different thing from owed and unverified.
    assert ledger.record("shutdown", {"started": None, "required": True, "off_at_end": False}) is None
    assert ledger.record("elsewhere", {"started": True}) is None
    assert ledger.report() == {"incurred": 3, "discharged": 1, "breached": 1, "outstanding": 1,
                               "by_rule": {"shutdown": 3}}


def test_a_register_separates_who_incurs_a_duty_from_who_settles_it():
    from domiknows.guard import AT_END, ObligationRegister, ObligationRule

    register = ObligationRegister([
        ObligationRule("shutdown", ("started", "required"), "off_at_end", AT_END)])
    assert register.monitored == frozenset({"off_at_end"})
    assert register.incurring == frozenset({"started", "required"})
    assert "shutdown" in register and register.of("absent") is None


@pytest.mark.parametrize("rule", [
    ("", ("a",), "b", "end"),
    ("r", (), "b", "end"),
    ("r", ("a",), "", "end"),
    ("r", ("a",), "b", "whenever"),
    ("r", ("a",), "a", "end"),
])
def test_an_obligation_rule_refuses_an_incoherent_declaration(rule):
    from domiknows.guard import ObligationRule

    with pytest.raises(ValueError):
        ObligationRule(*rule)
