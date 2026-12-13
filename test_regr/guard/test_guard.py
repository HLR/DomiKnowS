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
