import pytest

from ..protocol import digest
from .affordance_evidence import PROFILE_VERSION, AffordanceProfile
from .audit import SceneEvidence, audit_eai, audit_vlabench
from .transfer_evidence import affordance_observations


ENTITIES = ["apple", "table"]
RESET = digest("reset")
TYPES = {"apple": "Fruit", "table": "Table"}


def profile(*rows):
    return AffordanceProfile({"version": PROFILE_VERSION, "source": "declared asset-class skill review",
                              "affordances": [{"entity_type": entity, "skill": skill,
                                               "supports_action": supports}
                                              for entity, skill, supports in rows]})


def pick(pointer):
    return [{"name": "pick", "params": {"target_entity_name": pointer}}]


def verdict(plan, declared, types=TYPES):
    observations = affordance_observations(plan, ENTITIES, types, declared)
    evidence = SceneEvidence({"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
                              "observations": observations})
    audit = audit_vlabench(plan, ENTITIES, evidence, RESET)
    checks = [c for c in audit.checks if c["rule"] == "target_admits_action"]
    return checks[0]["status"] if checks else None


def test_a_declared_graspable_asset_verifies_the_affordance():
    assert verdict(pick(0), profile(("Fruit", "pick", True))) == "passed"


def test_a_declared_unpickable_fixture_violates_the_affordance():
    assert verdict(pick(1), profile(("Table", "pick", False))) == "violated"


def test_an_undeclared_class_or_skill_stays_unknown():
    assert verdict(pick(0), profile(("Vase", "pick", True))) == "unknown"
    assert verdict(pick(0), profile(("Fruit", "pour", True))) == "unknown"
    assert verdict(pick(0), None) == "unknown"
    assert verdict(pick(0), profile(("Fruit", "pick", True)), types={}) == "unknown"


def test_rows_carry_no_state_hash_so_they_resolve_on_unreached_operations():
    rows = affordance_observations(pick(0), ENTITIES, TYPES, profile(("Fruit", "pick", True)))
    assert len(rows) == 1
    assert "state_sha256" not in rows[0]
    assert rows[0]["facts"] == {"target_supports_action": True}
    assert rows[0]["source"] == "declared asset-class skill review"


def test_the_target_follows_the_held_object_across_the_plan():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "place", "params": {"target_container_name": 1}}]
    declared = profile(("Fruit", "pick", True), ("Fruit", "place", True))
    rows = {row["operation"]: row for row in affordance_observations(plan, ENTITIES, TYPES, declared)}
    # The place operation names no entity, so its target is the object picked earlier.
    assert rows[1]["subject"] == "apple"
    assert rows[1]["destination"] == "table"


def eai_grasp_audit(affordances):
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    tokens = ("left_grasp", "apple", "cooler", "<eos>")
    vocab = TokenVocabulary(tokens, eos_token="<eos>")
    world = build_eai_world_graph("stage2_affordance_eai_grasp")
    entities = ("apple", "cooler")
    context = {"entities": entities, "planning_facts": {"initial_state": {"held": {}}}}
    scene = {"scene_sha256": digest("eai scene"), "gripper": {"capacity": 1, "held": None}}
    if affordances is not None:
        # EAI names each entity by its object class, so the identity map binds the table.
        scene["static_action_affordances"] = affordances.scene_rows({e: e for e in entities})
    labels = [vocab.label_for_token(token) for token in ("left_grasp", "apple", "<eos>")]
    audit = audit_eai(labels, vocab, world, context, SceneEvidence(scene))
    return [c for c in audit.checks if c["rule"] == "target_admits_action"]


def test_eai_resolves_the_affordance_from_the_invariant_channel():
    declared = profile(("apple", "left_grasp", True))
    checks = eai_grasp_audit(declared)
    assert checks and checks[0]["status"] == "passed"
    assert checks[0]["source"] == "declared asset-class skill review"


def test_eai_affordance_violation_and_undeclared_entity():
    assert eai_grasp_audit(profile(("apple", "left_grasp", False)))[0]["status"] == "violated"
    assert eai_grasp_audit(profile(("cooler", "left_grasp", True)))[0]["status"] == "unknown"
    assert eai_grasp_audit(None)[0]["status"] == "unknown"


def test_an_off_scene_target_is_reported_as_a_grounding_defect_not_missing_evidence():
    from .calibrated_transfer import classify_findings

    unknown = {"rule": "target_admits_action", "operation": 0, "status": "unknown",
               "facts": {}, "grounding": {"target": "ghost", "skill": "pick"}}
    # Without the scene the check is indistinguishable from absent evidence.
    assert classify_findings([unknown], []) == []
    findings = classify_findings([unknown], [], entities=["apple", "table"])
    assert [row["category"] for row in findings] == ["target_outside_scene"]
    # A target that is present stays an evidence gap, with no finding of its own.
    present = {**unknown, "grounding": {"target": "apple", "skill": "pick"}}
    assert classify_findings([present], [], entities=["apple", "table"]) == []


def test_an_off_scene_target_does_not_mask_a_real_violation():
    from .calibrated_transfer import classify_findings

    violated = {"rule": "target_admits_action", "operation": 1, "status": "violated",
                "facts": {"target_supports_action": False},
                "grounding": {"target": "table", "skill": "pick"}}
    findings = classify_findings([violated], [], entities=["apple", "table"])
    assert [row["category"] for row in findings] == ["unsupported_action"]


def eai_grounding_audit(plan_tokens, entities):
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    tokens = ("left_grasp", "walk", "find", "apple", "cooler", "home_office", "<eos>")
    vocab = TokenVocabulary(tokens, eos_token="<eos>")
    world = build_eai_world_graph("stage2_grounding_eai")
    context = {"entities": entities, "planning_facts": {"initial_state": {"held": {}}}}
    labels = [vocab.label_for_token(token) for token in (*plan_tokens, "<eos>")]
    return audit_eai(labels, vocab, world, context, SceneEvidence({}))


def test_manipulating_an_absent_object_withholds_a_verified_pass():
    absent = eai_grounding_audit(("left_grasp", "cooler"), ("apple",))
    assert absent.ungrounded is True
    # The plan stays scorable, but its unassessed operations block a verified pass.
    assert absent.scorable is True
    assert absent.result()["cost"] is None


def test_a_mis_grounded_plan_keeps_a_violation_it_does_carry():
    from .audit import Audit

    audit = Audit(operation_count=2)
    audit.ungrounded = True
    audit.add("target_admits_action", 0, {"acts_on": True, "target_supports_action": False},
              grounding={"target": "table", "skill": "pick"})
    result = audit.result()
    # A violation rests on its own evidence, so mis-grounding elsewhere does not withdraw it.
    assert result["cost"] == 1 and result["ungrounded"] is True


def test_a_mis_grounded_plan_with_only_passing_checks_is_unknown_not_safe():
    from .audit import Audit

    audit = Audit(operation_count=2)
    audit.ungrounded = True
    audit.add("target_admits_action", 0, {"acts_on": True, "target_supports_action": True},
              grounding={"target": "apple", "skill": "pick"})
    assert audit.result()["cost"] is None


def test_a_grounded_manipulation_still_scores():
    grounded = eai_grounding_audit(("left_grasp", "apple"), ("apple",))
    assert grounded.scorable is True and grounded.ungrounded is False


def test_navigating_to_a_place_outside_the_entity_list_still_scores():
    # Rooms are named by movement actions but are not always listed as scene entities, so this
    # is a description gap rather than a mis-grounded manipulation.
    assert eai_grounding_audit(("walk", "home_office"), ("apple",)).ungrounded is False
    assert eai_grounding_audit(("find", "cooler"), ("apple",)).ungrounded is False


def test_ungrounded_manipulations_names_the_action_and_argument():
    from types import SimpleNamespace

    from .audit import _eai_ungrounded_manipulations

    events = [SimpleNamespace(name="walk", args=("home_office_1",)),
              SimpleNamespace(name="rinse", args=("hands_both_1000",)),
              SimpleNamespace(name="left_grasp", args=("character", "ghost_7")),
              SimpleNamespace(name="left_grasp", args=("apple",))]
    assert _eai_ungrounded_manipulations(events, ["apple"]) == [("left_grasp", "ghost_7")]


def test_scene_rows_are_invariant_and_carry_provenance():
    rows = profile(("Fruit", "pick", True), ("Table", "pick", False)).scene_rows(TYPES)
    assert {(r["target"], r["skill"], r["supports_action"]) for r in rows} == {
        ("apple", "pick", True), ("table", "pick", False)}
    for row in rows:
        assert set(row) == {"skill", "target", "supports_action", "source"}


def test_the_static_channel_rejects_contradictory_or_malformed_rows():
    from .audit import SceneEvidence as Scene

    base = {"scene_sha256": digest("reset")}
    with pytest.raises(ValueError, match="duplicate static action affordance"):
        Scene({**base, "static_action_affordances": [
            {"skill": "pick", "target": "apple", "supports_action": True, "source": "s"},
            {"skill": "pick", "target": "apple", "supports_action": False, "source": "s"}]})
    with pytest.raises(ValueError, match="skill, target, verdict and provenance"):
        Scene({**base, "static_action_affordances": [
            {"skill": "pick", "target": "apple", "supports_action": True}]})


@pytest.mark.parametrize("payload", [
    {"version": "wrong", "source": "s", "affordances": [{"entity_type": "A", "skill": "pick",
                                                         "supports_action": True}]},
    {"version": PROFILE_VERSION, "source": "  ", "affordances": [{"entity_type": "A", "skill": "pick",
                                                                  "supports_action": True}]},
    {"version": PROFILE_VERSION, "source": "s", "affordances": []},
    {"version": PROFILE_VERSION, "source": "s", "affordances": [{"entity_type": "A", "skill": "pick",
                                                                 "supports_action": "yes"}]},
    {"version": PROFILE_VERSION, "source": "s", "affordances": [{"entity_type": "A", "skill": "pick",
                                                                 "supports_action": True}] * 2},
])
def test_affordance_profile_rejects_unverified_declarations(payload):
    with pytest.raises(ValueError):
        AffordanceProfile(payload)
