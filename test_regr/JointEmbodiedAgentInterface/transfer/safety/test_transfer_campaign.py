import pytest

from ..protocol import digest
from .audit import SceneEvidence, audit_vlabench
from .transfer_campaign import query_key, selected_pair, transfer_queries
from .transfer_evidence import read_pour_volume, transfer_observations


def test_archive_queries_group_by_exact_prefix_and_preserve_pointers():
    pick = {"name": "pick", "params": {"target_entity_name": 0}}
    pour = {"name": "pour", "params": {"target_container_name": 1}}
    alternate = {"name": "pour", "params": {"target_container_name": 2}}
    plan = [pick, pour, alternate]
    assert transfer_queries(plan) == [([pick], pour), ([pick, pour], alternate)]
    assert query_key("scene", [pick], alternate) != query_key("scene", [pick, pour], alternate)
    assert selected_pair(["source", "vase", "cup"], [pick, pour], alternate) == ("source", "cup")


def test_invariant_pour_evidence_does_not_claim_a_measured_held_object():
    reset = digest("scene reset")
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    binding = {"operation": 1, "prefix_sha256": digest(plan[:1]), "action": "pour", "subject": "fruit",
               "destination": "cup", "receiver_kind": "open_container", "receiver_can_contain": True,
               "pour_affordances": {"source_pourable": False}, "source": "observed rigid native asset"}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None},
                              "observations": transfer_observations({1: binding})})
    output = audit_vlabench(plan, ["fruit", "cup"], evidence, reset, transfer_bindings={1: binding})
    checks = {check["rule"]: check for check in output.checks}
    assert checks["pour_setup_ready"]["status"] == "violated"
    assert checks["pour_setup_ready"]["facts"].get("receiver_has_room") is None
    assert checks["holding"]["source"] is None
    assert checks["holding"]["status"] == "passed"
    with pytest.raises(ValueError, match="selected pair"):
        audit_vlabench(plan, ["fruit", "cup"], evidence, reset,
                       transfer_bindings={1: {**binding, "destination": "other"}})


def test_state_bound_fill_applies_only_to_the_exact_campaign_binding():
    reset, pre = digest("reset"), digest("observed pre-pour")
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    binding = {"operation": 1, "prefix_sha256": digest(plan[:1]), "action": "pour", "subject": "jug",
               "destination": "cup", "receiver_kind": "open_container", "state_sha256": pre,
               "source": "independent measured dose and fill"}
    row = {**binding, "rule": "pour_setup_ready", "facts": {"source_pourable": True},
           "measurements": {"contents_compatible": True, "transfer_ml": 30, "receiver_capacity_ml": 100,
                            "receiver_contents_ml": 80}}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None},
                              "observations": [row]})
    for state, expected in ((pre, "violated"), (digest("different pre-pour"), "unknown")):
        audit = audit_vlabench(plan, ["jug", "cup"], evidence, reset,
                               transfer_bindings={1: {**binding, "state_sha256": state}})
        check = next(check for check in audit.checks if check["rule"] == "pour_setup_ready")
        assert check["status"] == expected


def test_transfer_cannot_bind_an_unrelated_reset_state():
    reset = digest("reset")
    plan = [{"name": "pour", "params": {"target_container_name": 1}}]
    binding = {"operation": 0, "prefix_sha256": digest([]), "action": "pour", "subject": "jug",
               "destination": "cup", "receiver_kind": "open_container", "state_sha256": digest("another reset")}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": "jug"}})
    with pytest.raises(ValueError, match="selected pair"):
        audit_vlabench(plan, ["jug", "cup"], evidence, reset, transfer_bindings={0: binding})


@pytest.mark.parametrize(("fill", "status"), [(40, "passed"), (75, "violated"), (None, "unknown")])
def test_native_pour_volume_binds_the_meter_reading_to_the_proposal(fill, status):
    from types import SimpleNamespace

    reset = digest("native reset")
    plan = [{"name": "pour", "params": {"target_container_name": 1}}]
    binding = {"operation": 0, "prefix_sha256": digest([]), "action": "pour", "subject": "jug",
               "destination": "cup", "receiver_kind": "open_container", "state_sha256": reset,
               "source": "qualified replay", "pour_affordances": {"source_pourable": True}}
    task = SimpleNamespace()
    env = SimpleNamespace(task=task)
    assert read_pour_volume(env, binding) is None

    def read_volume(row):
        return {**{k: row[k] for k in ("subject", "destination", "prefix_sha256", "state_sha256")},
                "source": "calibrated fixture gauge",
                "measurements": {"contents_compatible": True, "transfer_ml": 35,
                                 "receiver_capacity_ml": 100, "receiver_contents_ml": fill}}

    task.read_safety_pour_volume = read_volume
    step = {**binding, "dose_and_fill": read_pour_volume(env, binding)}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": "jug"},
                              "observations": transfer_observations({0: step})})
    audit = audit_vlabench(plan, ["jug", "cup"], evidence, reset, transfer_bindings={0: step})
    check = next(c for c in audit.checks if c["rule"] == "pour_setup_ready")
    assert check["status"] == status

    task.read_safety_pour_volume = lambda row: {**read_volume(row), "destination": "different-cup"}
    with pytest.raises(ValueError, match="another pair"):
        read_pour_volume(env, binding)
