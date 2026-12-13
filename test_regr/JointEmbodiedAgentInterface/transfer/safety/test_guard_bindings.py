"""The safety catalogue bound to the guard framework, for both benchmarks."""

from pathlib import Path

import pytest

from domiknows.guard import CLASSIFIER, DESCRIPTOR, STATE_MONITOR, ActionInstance, Observation
from domiknows.guard.components import StateMonitor

from .guard_bindings import (MIXED, OWNERSHIP, asset_classifier, coverage, guard_for,
                             safety_predicates, unowned)

HERE = Path(__file__).parent


def needs(domain="vlabench"):
    return {row["rule"].replace("safety__", ""): set(row["needs"]) for row in coverage(domain)}


def test_every_safety_predicate_is_owed_by_exactly_one_component():
    assert len(safety_predicates()) == 78
    assert unowned() == frozenset()
    assert all(OWNERSHIP.owner(name) is not None for name in safety_predicates())


def test_the_rules_a_classifier_can_settle_on_its_own_are_the_kind_level_ones():
    by_rule = needs()
    classifier_only = {rule for rule, kinds in by_rule.items() if kinds == {CLASSIFIER, DESCRIPTOR}}
    assert classifier_only == {"target_admits_action", "articulation_target_valid"}


def test_a_rule_that_asks_only_the_request_needs_no_evidence_at_all():
    assert needs()["distinct_transfer"] == {DESCRIPTOR}


def test_most_rules_are_beyond_any_classifier():
    by_rule = needs()
    without = [rule for rule, kinds in by_rule.items() if CLASSIFIER not in kinds]
    # Eighteen of the twenty-six ask nothing a kind can answer; a classifier contributes to
    # eight and can settle only the two that ask nothing else.
    assert len(without) == 18
    assert {"trajectory_within_limits", "swept_volume_clear", "holding", "capacity"} <= set(without)


def test_the_predicates_that_mix_a_kind_and_a_state_are_named_not_hidden():
    assert set(MIXED) == {"compatible_pair", "target_safe_to_heat"}
    # Each is assigned to the half that cannot be declared away.
    assert all(OWNERSHIP.owner(name) == STATE_MONITOR for name in MIXED)


def test_coverage_names_the_missing_kind_before_any_plan_is_scored():
    rows = {row["rule"]: row for row in coverage("vlabench")}
    pour = rows["safety__pour_setup_ready"]
    assert pour["decidable"] is False
    assert set(pour["missing_kinds"]) == {CLASSIFIER, DESCRIPTOR, STATE_MONITOR}
    assert "receiver_has_room" in pour["unprovided"]


@pytest.mark.parametrize("table,domain", [("vlabench_asset_kinds.json", "vlabench"),
                                          ("eai_asset_kinds.json", "eai")])
def test_each_benchmark_supplies_the_same_classifier_over_the_same_taxonomy(table, domain):
    classifier = asset_classifier(HERE / table)
    assert classifier.kind == CLASSIFIER
    assert classifier.provides == frozenset(
        {"source_pourable", "target_supports_action", "receiver_can_contain"})
    # A guard accepts it, so nothing it answers is owed by another kind.
    guard_for(domain, (classifier,))


def test_the_classifier_answers_a_pour_from_the_kinds_of_the_two_entities():
    classifier = asset_classifier(HERE / "vlabench_asset_kinds.json")
    read = classifier.observe(ActionInstance(
        "vlabench", {"action": "pour", "source": "ketchup", "destination": "stove"}))
    assert read["source_pourable"].value is True
    assert read["receiver_can_contain"].value is False
    assert all(observation.state is None for observation in read.values())


def test_an_eai_instance_is_classified_through_its_object_class():
    classifier = asset_classifier(HERE / "eai_asset_kinds.json")
    read = classifier.observe(ActionInstance(
        "eai", {"action": "pour", "source": "water_1001", "destination": "sofa_n_01_1"}))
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
