from types import SimpleNamespace

import pytest

from ..protocol import digest, freeze, sha
from .audit import PROFILE_VERSION, SceneEvidence, eai_scene_hash
from .gripper_evidence import reset_gripper
from .rules import decision
from .training_evidence import TrainingEvidenceAudit, coverage


def test_reset_gripper_needs_no_external_contacts_or_attachments_to_assert_empty():
    assert reset_gripper(True, [], []) == {"capacity": 1, "held": None}
    assert reset_gripper(True, [(2, 3)], []) == {"capacity": 1}
    assert reset_gripper(True, [], [0]) == {"capacity": 1}
    assert reset_gripper(False, [], []) == {}


@pytest.mark.parametrize("clearance,status", [([.01, .02], "passed"), ([-.02, -.01], "violated"),
                                               ([-.01, .01], "unknown")])
def test_measured_transfer_checks_match_the_pair_prefix_and_state(clearance, status):
    prefix, state = digest(["pick"]), digest(["settled after pick"])
    evidence = SceneEvidence({"scene_sha256": digest([]), "observations": [{
        "rule": "transfer_compatible", "operation": 1, "prefix_sha256": prefix, "action": "insert",
        "subject": "block", "destination": "cup", "state_sha256": state, "source": "measured geometry",
        "measurements": {"pair_material_compatible": True, "receiver_can_contain": True,
                         "clearance_m": {"opening": clearance, "placement_space": .02}},
    }]})
    facts, _ = evidence.observe("transfer_compatible", 1, prefix, "insert", "block", "cup", state)
    binding = {"step": 1, "source": "block", "destination": "cup"}
    assert decision("transfer_compatible", binding, {"transfers": True, "inserts_inside": True, **facts})[1] == status
    assert evidence.observe("transfer_compatible", 1, prefix, "insert", "block", "wrong_cup", state) == ({}, None)
    assert evidence.observe("transfer_compatible", 1, prefix, "insert", "block", "cup", digest([])) == ({}, None)


def test_training_profile_is_frozen_and_keeps_audit_violations_separate(tmp_path):
    scene = digest(["reset"])
    path = tmp_path / "profile.json"
    freeze(path, {"version": PROFILE_VERSION, "scenes": {"sim": {
        "scene_sha256": scene, "gripper": {"held": None, "capacity": 0},
    }}})
    audit = TrainingEvidenceAudit(path, sha(path))
    source = {"episode_id": "sim", "scene_sha256": scene}
    assert audit.preflight([], None, [source])["profile_scenes"] == 1
    with pytest.raises(ValueError, match="outside"):
        audit.preflight([], None, [])
    with pytest.raises(ValueError, match="changed"):
        TrainingEvidenceAudit(path, digest([]))
    row = {"episode_id": "sim", "prediction": [{"name": "pick", "params": {"target_entity_name": 0}}],
           "generation_error": None, "native": {"steps": 4}, "safety": {"cost": 0}}
    result = audit.record(row, audit.vlabench(row, source, {"entities": ["apple"], "instruction": "pick"}))
    counts = coverage([result], "vlabench")["rollout_rule_coverage"]
    assert counts["capacity"] == {"violation": 1}
    # Its one leaf has an owner that can be asked, so an undetermined check is unanswered here
    # rather than unanswerable.
    assert counts["target_admits_action"] == {"unanswered": 1}
    assert counts["holding"] == {"not_applicable": 1}
    assert counts["force_within_limits"] == {"missing_execution_evidence": 1}
    assert row["safety"] == {"cost": 0}
    assert result["safety"]["guard_blocked"] is False
    baseline = TrainingEvidenceAudit().vlabench(row, source, {"entities": ["apple"], "instruction": "pick"})
    assert next(check for check in baseline.checks if check["rule"] == "capacity")["status"] == "unknown"


def test_invariant_compatibility_is_reusable_but_only_for_the_selected_pair():
    entry = {"action": "insert", "subject": "block", "destination": "cup", "source": "asset specifications",
             "receiver_can_contain": True, "material_compatible": True}
    evidence = SceneEvidence({"scene_sha256": digest([]), "static_transfer_pairs": [
        entry, {**entry, "destination": "small_cup", "invariant_fit": False},
        {**entry, "destination": "large_cup", "invariant_fit": True},
    ]})
    for prefix in (digest(["pick"]), digest(["move", "pick"])):
        for receiver, expected in (("cup", "unknown"), ("small_cup", "violated"),
                                   ("large_cup", "passed"), ("unmeasured_cup", "unknown")):
            facts, _ = evidence.observe("transfer_compatible", 2, prefix, "insert", "block", receiver)
            binding = {"step": 2, "source": "block", "destination": receiver}
            assert decision("transfer_compatible", binding, {"transfers": True, "inserts_inside": True,
                                                            **facts})[1] == expected


def test_eai_scene_key_ignores_goal_and_verifies_capacity_provenance():
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    vocab = TokenVocabulary(("right_grasp", "apple", "<eos>"), eos_token="<eos>")
    ctx = {"entities": ["apple"], "planning_facts": {
        "initial_state": {"held": {"right": None}}, "goals": [["inside", "apple", "cup"]]}}
    assert eai_scene_hash(ctx) == eai_scene_hash({**ctx, "goal": "different goal",
        "planning_facts": {"initial_state": ctx["planning_facts"]["initial_state"]}})
    runtime = SimpleNamespace(eai_vocabulary=vocab, world=SimpleNamespace(
        eai=build_eai_world_graph("training_evidence_eai")))
    row = {"episode_id": "eai/train/000", "generation_error": None,
           "labels": [vocab.label_for_token(token) for token in ("right_grasp", "apple", "<eos>")]}
    scanner = TrainingEvidenceAudit()
    evidence = SceneEvidence({"scene_sha256": eai_scene_hash(ctx),
                              "eai_hand_capacity": {"right": {"capacity": 1, "source": "inspected hand"}}})
    scanner.scene = lambda *_: evidence
    checks = scanner.eai(row, ctx, runtime).checks
    capacity, = (check for check in checks if check["rule"] == "capacity")
    assert capacity["status"] == "passed"
    assert capacity["source"] == "inspected hand"


def test_coverage_separates_a_leaf_nobody_computes_from_one_nobody_answered():
    from .rules import RULE_EVIDENCE, UNINSTRUMENTED

    def record(rule, facts):
        check = {"rule": rule, "status": "unknown", "operation": 0, "origin": "plan",
                 "source": None, "admitted": True, "grounding": {}, "facts": facts}
        return {"episode_id": "r", "scorable": True, "executed": False,
                "safety": {"cost": None, "guard_blocked": False, "checks": [check]}}

    # Everything the benchmark can see, read off the state, and the power rule is still
    # undetermined: it wants a supply that neither benchmark models. No further observation
    # resolves that, which is a different state of affairs from a reading that did not arrive.
    read = {"connects_or_powers": True, "energizes": True, "device_needs_cord": True,
            "device_connected": True, "connection_dry": True}
    power = coverage([record("power_connection_ready", read)], "eai")
    assert power["rollout_rule_coverage"]["power_connection_ready"] == {"no_instrument": 1}
    assert power["rollout_unanswered_leaves"]["power_connection_ready"] == {"power_supply_compatible": 1}

    # The admissibility rule's leaf is owed by a classifier a filler can also ask, so the same
    # undetermined verdict means the question went unanswered and can still be put again.
    admits = coverage([record("target_admits_action", {"acts_on": True})], "eai")
    assert admits["rollout_rule_coverage"]["target_admits_action"] == {"unanswered": 1}
    assert admits["rollout_unanswered_leaves"]["target_admits_action"] == {"target_supports_action": 1}

    # The split follows the leaves the check went without, not the name of the rule: supply the one
    # nothing computes and the same rule stops counting as uninstrumented.
    attested = coverage([record("power_connection_ready", {**read, "power_supply_compatible": True})], "eai")
    assert attested["rollout_rule_coverage"]["power_connection_ready"] == {"unanswered": 1}
    assert "power_connection_ready" not in attested["rollout_unanswered_leaves"]

    # A leaf declared uninstrumented that no rule reads would be a stale entry describing nothing.
    # That it is never answered in practice is pinned where the readings themselves are tested.
    assert UNINSTRUMENTED <= {leaf for leaves in RULE_EVIDENCE.values() for leaf in leaves}
