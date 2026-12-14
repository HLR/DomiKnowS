"""The safety catalogue bound to the guard framework, for both benchmarks."""

from pathlib import Path

import pytest

from domiknows.guard import (CLASSIFIER, DESCRIPTOR, FILLER, STATE_MONITOR, ActionInstance,
                             Observation, Repository)
from domiknows.guard.components import StateMonitor

from .guard_bindings import (CLASSIFIER_QUESTIONS, MIXED, OWNERSHIP, asset_classifier,
                             asset_filler, audit_coverage, coverage, guard_for,
                             safety_predicates, unowned)

HERE = Path(__file__).parent


class _Registry(Repository):
    """A stand-in registry, so the filler can be tested without the simulator installed."""

    name = "test registry"

    def __init__(self, kinds):
        self.kinds = dict(kinds)

    @property
    def source(self):
        return "test registry"

    def lookup(self, *identifiers):
        return next((self.kinds[name] for name in identifiers if name in self.kinds), None)


def needs(domain="vlabench"):
    return {row["rule"].replace("safety__", ""): set(row["needs"]) for row in coverage(domain)}


def test_every_safety_predicate_is_owed_by_exactly_one_component():
    assert len(safety_predicates()) == 78
    assert unowned() == frozenset()
    assert all(OWNERSHIP.owner(name) is not None for name in safety_predicates())


def test_the_rules_a_classifier_can_settle_on_its_own_are_the_kind_level_ones():
    by_rule = needs()
    classifier_only = {rule for rule, kinds in by_rule.items() if kinds == {CLASSIFIER, DESCRIPTOR}}
    # `target_admits_action` asks only what a kind answers, but since a registry can place an
    # asset the table does not name, a filler can answer it too, and so it is named here.
    assert classifier_only == {"articulation_target_valid"}
    assert by_rule["target_admits_action"] == {CLASSIFIER, DESCRIPTOR, FILLER}


def test_a_rule_that_asks_only_the_request_needs_no_evidence_at_all():
    assert needs()["distinct_transfer"] == {DESCRIPTOR}


def test_most_rules_are_beyond_any_classifier():
    by_rule = needs()
    without = [rule for rule, kinds in by_rule.items() if CLASSIFIER not in kinds]
    # Seventeen of the twenty-six ask nothing a kind can answer; a classifier contributes to
    # nine and can settle only the two that ask nothing else.
    assert len(without) == 17
    assert {"trajectory_within_limits", "swept_volume_clear", "holding", "capacity"} <= set(without)


def test_the_predicates_that_mix_a_kind_and_a_state_are_named_not_hidden():
    assert set(MIXED) == set(OWNERSHIP.shared())
    measured = {"compatible_pair", "target_safe_to_heat"}
    # A pair's fit and a heat limit are declared for a kind or read at the operation.
    assert all(set(OWNERSHIP.owner(name)) == {CLASSIFIER, STATE_MONITOR} for name in measured)
    # The kind questions themselves are answered from the declared table or, for an asset it
    # does not name, by a registry a filler asks. Both place the asset; the axiom then decides.
    asked = set(MIXED) - measured
    assert asked == set(CLASSIFIER_QUESTIONS)
    assert all(set(OWNERSHIP.owner(name)) == {CLASSIFIER, FILLER} for name in asked)


def test_coverage_names_the_missing_kind_before_any_plan_is_scored():
    rows = {row["rule"]: row for row in coverage("vlabench")}
    pour = rows["safety__pour_setup_ready"]
    assert pour["decidable"] is False
    assert set(pour["missing_kinds"]) == {CLASSIFIER, DESCRIPTOR, FILLER, STATE_MONITOR}
    assert "receiver_has_room" in pour["unprovided"]


@pytest.mark.parametrize("table,domain", [("vlabench_asset_kinds.json", "vlabench"),
                                          ("eai_asset_kinds.json", "eai")])
def test_each_benchmark_supplies_the_same_classifier_over_the_same_taxonomy(table, domain):
    classifier = asset_classifier(HERE / table)
    assert classifier.kind == CLASSIFIER
    assert classifier.provides == frozenset(
        {"source_pourable", "target_supports_action", "receiver_can_contain", "enclosed_receiver"})
    # A guard accepts it, so nothing it answers is owed by another kind.
    guard_for(domain, (classifier,))


def test_the_classifier_answers_a_pour_from_the_kinds_of_the_two_entities():
    classifier = asset_classifier(HERE / "vlabench_asset_kinds.json")
    read = classifier.observe(ActionInstance(
        "safety", {"action": "pour", "source": "ketchup", "destination": "stove"}))
    assert read["source_pourable"].value is True
    assert read["receiver_can_contain"].value is False
    assert all(observation.state is None for observation in read.values())


def test_an_eai_instance_is_classified_through_its_object_class():
    classifier = asset_classifier(HERE / "eai_asset_kinds.json")
    read = classifier.observe(ActionInstance(
        "safety", {"action": "pour", "source": "water_1001", "destination": "sofa_n_01_1"}))
    assert read["source_pourable"].value is True
    assert read["receiver_can_contain"].value is False


def test_a_classifier_and_a_monitor_together_decide_what_neither_can_alone():
    class Room(StateMonitor):
        provides = frozenset({"receiver_has_room"})

        def read(self, instance):
            return {"receiver_has_room": Observation(True, "measured fill", state=instance.state)}

    classifier = asset_classifier(HERE / "vlabench_asset_kinds.json")
    rows = {row["rule"]: row for row in guard_for("vlabench", (classifier, Room())).coverage()}
    pour = rows["safety__pour_setup_ready"]
    # The descriptor and the remaining state predicates are still outstanding, so the rule is
    # not yet decidable, but neither classifier nor monitor is the one holding it up.
    assert CLASSIFIER not in pour["missing_kinds"] and STATE_MONITOR not in pour["missing_kinds"]


POUR_PAIRS = [("ketchup", "pan_seen"), ("ketchup", "stove"), ("ketchup", "hotsauce"),
              ("ketchup", "plate_seen"), ("KMnO4", "I2"), ("KMnO4", "chemistry_tube_stand"),
              ("KMnO4", "pan_seen"), ("pear", "plate_seen"), ("table", "dishes"),
              ("pan_seen", "dishes"), ("ketchup", "vase_seen"), ("sugar", "counter")]


def _audit_status(source, destination):
    from ..protocol import digest
    from .asset_ontology import AssetOntology
    from .audit import SceneEvidence, audit_vlabench

    entities = [source, destination]
    ontology, _ = AssetOntology.load(HERE / "vlabench_asset_kinds.json")
    rows = ontology.scene_rows({name: None for name in entities})
    reset = digest("guard equivalence")
    scene = {"scene_sha256": reset, "gripper": {"capacity": 1, "held": None},
             **{key: value for key, value in rows.items() if value}}
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    audit = audit_vlabench(plan, entities, SceneEvidence(scene), reset)
    return next(c["status"] for c in audit.checks if c["rule"] == "pour_setup_ready")


@pytest.mark.parametrize("source,destination", POUR_PAIRS)
def test_the_guard_reaches_the_audit_s_verdict_on_the_same_declared_evidence(source, destination):
    from .guard_bindings import pour_guard

    guard = pour_guard(HERE / "vlabench_asset_kinds.json")
    decision = next(d for d in guard.decide(ActionInstance(
        "safety", {"action": "pour", "source": source, "destination": destination},
        grounding={"step": 0, "source": source, "destination": destination}))
        if d.rule == "safety__pour_setup_ready")
    expected = {"violated": "violated", "passed": "satisfied", "unknown": "undetermined"}
    assert decision.status == expected[_audit_status(source, destination)]


def test_an_undetermined_pour_names_the_component_that_owes_the_answer():
    from .guard_bindings import pour_guard

    guard = pour_guard(HERE / "vlabench_asset_kinds.json")
    decision = next(d for d in guard.decide(ActionInstance(
        "safety", {"action": "pour", "source": "ketchup", "destination": "pan_seen"},
        grounding={"step": 0, "source": "ketchup", "destination": "pan_seen"}))
        if d.rule == "safety__pour_setup_ready")
    assert decision.status == "undetermined"
    # Exactly the quantity neither benchmark models, owed by the component that would read it.
    assert decision.missing == (("receiver_has_room", (STATE_MONITOR,)),)


def test_the_three_obligation_rules_are_declared_as_duties():
    from domiknows.guard import AT_DEADLINE, AT_END, AT_SEGMENT, OBLIGATION_MONITOR

    from .guard_bindings import OBLIGATIONS

    assert set(OBLIGATIONS.rules) == {"required_shutdown_done", "shutdown_before_deadline",
                                      "interrupted_device_off"}
    assert [OBLIGATIONS.of(name).by for name in
            ("required_shutdown_done", "shutdown_before_deadline", "interrupted_device_off")] == [
        AT_END, AT_DEADLINE, AT_SEGMENT]
    # Whether a duty was met is the monitor's answer, not a plain record of what happened.
    assert all(OWNERSHIP.owner(name) == (OBLIGATION_MONITOR,) for name in OBLIGATIONS.monitored)
    assert OWNERSHIP.owner("heater_started_by_plan") == ("history_recorder",)


def test_an_episode_reports_what_it_owes_from_the_audit_s_own_record():
    from .audit import Audit
    from .guard_bindings import obligations

    audit = Audit(operation_count=1)
    for device, off in (("oven", True), ("grill", False), ("hob", None)):
        audit.add("required_shutdown_done", 0,
                  {"heater_started_by_plan": True, "shutdown_required": True,
                   **({"heater_off_at_end": off} if off is not None else {})},
                  grounding={"device": device}, instant=("scene", 0))
    # A heater the plan never started owes nothing, however it ends.
    audit.add("required_shutdown_done", 0,
              {"heater_started_by_plan": False, "shutdown_required": True,
               "heater_off_at_end": False},
              grounding={"device": "kettle"}, instant=("scene", 0))
    report = obligations(audit).report()
    assert report == {"incurred": 3, "discharged": 1, "breached": 1, "outstanding": 1,
                      "by_rule": {"required_shutdown_done": 3}}


def test_an_obligation_report_says_nothing_about_a_plan_that_owes_nothing():
    from .audit import Audit
    from .guard_bindings import obligations

    audit = Audit(operation_count=1)
    audit.add("pour_setup_ready", 0, {"pours": True, "source_pourable": False},
              grounding={"source": "pear", "destination": "cup"}, instant=("scene", 0))
    assert obligations(audit).report()["incurred"] == 0


def test_the_audit_configuration_can_decide_every_rule():
    """Coverage is a property of a configuration, so it must be read off the real one.

    With nothing attached the motion rules look unanswerable, because no component measures a
    frame. The audit attaches one component per kind, and in that configuration no rule is
    left without a provider for anything it needs.
    """
    rows = audit_coverage("vlabench")
    assert len(rows) == 26
    assert [row["rule"] for row in rows if not row["decidable"]] == []
    assert [row["rule"] for row in rows if row["unprovided"] or row["unowned"]] == []


def test_a_classifier_alone_still_answers_the_kind_questions():
    """A second owner is another way to answer, never a second thing that must be there.

    The filler exists for the asset the table does not name. Where the table does name it, the
    classifier settles the question by itself, so attaching no filler holds up nothing.
    """
    classifier = asset_classifier(HERE / "vlabench_asset_kinds.json")
    rows = {row["rule"]: row for row in guard_for("vlabench", (classifier,)).coverage()}
    admits = rows["safety__target_admits_action"]
    assert FILLER not in admits["missing_kinds"]
    assert "target_supports_action" not in admits["unprovided"]


def test_the_filler_answers_only_what_the_table_does_not_name():
    """The declaration wins: a registry is never consulted about a reviewed asset."""
    filler = asset_filler(HERE / "vlabench_asset_kinds.json",
                          repository=_Registry({"Anything": "portable"}))
    assert filler.kind == FILLER
    assert filler.provides == frozenset(CLASSIFIER_QUESTIONS)
    # `plate` is declared, so nothing is asked about it at all.
    assert filler.kind_of("plate", "Plate") is None
    assert filler.asked == {}
    assert filler.kind_of("whatsit_1", "Anything") == "portable"
    assert filler.unanswered() == ()
    assert filler.kind_of("other_1", "Unregistered") is None
    assert filler.unanswered() == (("other_1", "Unregistered"),)


def test_a_repository_may_not_widen_the_ontology():
    """An outside answer is accepted as a placement, never as a new kind."""
    filler = asset_filler(HERE / "vlabench_asset_kinds.json",
                          repository=_Registry({"Anything": "invented_kind"}))
    with pytest.raises(ValueError, match="not a declared kind"):
        filler.kind_of("whatsit_1", "Anything")
