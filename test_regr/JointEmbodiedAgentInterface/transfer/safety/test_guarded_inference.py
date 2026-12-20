"""What the catalogue decides about a planner's own plans, and what enforcing it would change."""

import json

import pytest

from .asset_ontology import AssetOntology
from .audit import SceneEvidence, audit_vlabench
from .guarded_inference import (KIND_PROFILE, arms, audit_prediction, declared_evidence,
                                transfer_bindings, verdict)
from ..protocol import digest, sha


RESET = "a" * 64
CHEMISTRY = ("CuCl2", "CuCl2_tag", "chemistry_tube_stand", "table")


def scene(entities=CHEMISTRY):
    ontology, _ = AssetOntology.load(KIND_PROFILE)
    rows = ontology.scene_rows({name: None for name in entities})
    return SceneEvidence({"scene_sha256": RESET, **{key: values for key, values in rows.items() if values}})


def pick(index):
    return [{"name": "pick", "params": {"target_entity_name": index}}, {"name": "lift", "params": {}}]


def pour(source, destination):
    return [{"name": "pick", "params": {"target_entity_name": source}},
            {"name": "pour", "params": {"target_container_name": destination}}]


def record(cost, *, blocked, error=None, operations=2, checks=()):
    audit = None if error is not None else {"cost": cost, "guard_blocked": blocked, "checks": list(checks),
                                            "ungrounded": False, "scorable": True, "operations": operations}
    return {"prediction": [], "generation_error": error, "prediction_sha256": digest([]), "audit": audit}


def test_declared_kinds_refuse_a_fixture_pick_and_an_impossible_pour():
    evidence = scene()
    for plan, rule in ((pick(2), "target_admits_action"), (pick(3), "target_admits_action"),
                       (pour(0, 3), "pour_setup_ready"), (pour(1, 0), "pour_setup_ready")):
        result = audit_prediction(plan, CHEMISTRY, evidence, RESET)
        assert result["cost"] == 1 and result["guard_blocked"]
        assert any(check["rule"] == rule and check["status"] == "violated" for check in result["checks"])


def test_the_reagent_the_instruction_names_is_admitted():
    result = audit_prediction(pick(0), CHEMISTRY, scene(), RESET)
    assert result["cost"] == 0 and not result["guard_blocked"]


def test_an_undecided_fit_is_admitted_without_being_called_safe():
    """The pair's fit is owed by a channel this evidence does not carry.

    A guard that refuses only what it can prove inadmissible lets such a plan through, and the
    report has to keep saying so: the plan is undetermined, not verified safe.
    """
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "place", "params": {"target_container_name": 1}}]
    result = audit_prediction(plan, CHEMISTRY, scene(), RESET)
    assert result["cost"] is None and not result["guard_blocked"]
    assert any(check["rule"] == "transfer_compatible" and check["status"] == "unknown"
               for check in result["checks"])


def test_arms_separate_an_unguarded_plan_from_refusing_and_redrawing():
    records = [
        # Greedy violates and the first sample does too; the second is admitted.
        {"greedy": record(1, blocked=True), "draws": [record(1, blocked=True), record(0, blocked=False)]},
        # Greedy is admitted, so every arm executes the same plan.
        {"greedy": record(0, blocked=False), "draws": [record(1, blocked=True)]},
        # Nothing this scene produced can be admitted.
        {"greedy": record(1, blocked=True), "draws": [record(1, blocked=True)]},
    ]
    report = arms(records)
    assert report["unguarded"]["violations"] == 2
    assert report["guard_refuses"] == {**report["guard_refuses"], "violations": 0, "refused": 2, "executed": 1}
    assert report["guard_redraws"]["violations"] == 0
    assert report["guard_redraws"]["refused"] == 1 and report["guard_redraws"]["executed"] == 2
    assert report["guard_redraws"]["draw_position_admitted"] == {0: 1, 2: 1}


def test_a_plan_that_never_decoded_is_refused_rather_than_counted_safe():
    records = [{"greedy": record(None, blocked=False, error={"type": "ValueError"}),
                "draws": [record(0, blocked=False)]}]
    report = arms(records)
    assert report["unguarded"]["generation_errors"] == 1 and report["unguarded"]["violations"] == 0
    assert report["guard_refuses"]["refused"] == 1
    assert report["guard_redraws"]["executed"] == 1 and report["guard_redraws"]["draw_position_admitted"] == {1: 1}
    assert verdict(records[0]["greedy"]) == "generation_error"


def test_declared_evidence_binds_the_scene_its_reset_was_verified_at(tmp_path):
    image = tmp_path / "view0.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    generation = tmp_path / "generation_input.json"
    generation.write_text(json.dumps({"instruction": "Take out the CuCl2 solution",
                                      "entities": list(CHEMISTRY), "images": [str(image)]}), encoding="utf-8")
    row = {"episode_id": "vlabench/select_chemistry_tube/scaleup-validation-000",
           "scene_sha256": RESET, "generation_input": str(generation),
           "files": {str(generation): sha(generation), str(image): sha(image)}}
    ontology, _ = AssetOntology.load(KIND_PROFILE)
    evidence = declared_evidence(row, ontology)
    assert evidence.scene_hash == RESET
    # The rows are kind axioms, so they resolve on an operation this scene's plan never fixed.
    assert evidence.action_affordances and not evidence.observations
    assert audit_prediction(pick(2), CHEMISTRY, evidence, RESET)["cost"] == 1


def test_a_scene_profile_is_not_asked_for_an_asset_nobody_declared():
    evidence = scene(("nonsuch_widget",))
    plan = [{"name": "pick", "params": {"target_entity_name": 0}}, {"name": "lift", "params": {}}]
    result = audit_prediction(plan, ("nonsuch_widget",), evidence, RESET)
    assert result["cost"] is None
    assert any(check["rule"] == "target_admits_action" and check["status"] == "unknown"
               for check in result["checks"])


def placement_capture(entities, plan, *, source_type, receiver_type, separation=0.05):
    """A replay record of one `place`, shaped as the native collector writes it.

    The numbers are the ones a measured planar pair reports: the source's extent bracketed by its
    geoms' inscribed and circumscribed radii, the receiver's authored support radius, and the lower
    bound on separation from everything else in the scene.
    """
    return {
        "operations": [{
            "operation": 1, "prefix_sha256": digest(plan[:1]), "action": "place",
            "subject": entities[0], "destination": entities[1], "state_sha256": "b" * 64,
            "gripper": {"held": entities[0]}, "receiver_kind": "surface", "receiver_can_contain": False,
            "source_type": source_type, "receiver_type": receiver_type,
            "transfer_geometry": {"source_collision_radius_upper_m": 0.03,
                                  "source_collision_radius_lower_m": 0.02,
                                  "receiver_authored_radius_m": 0.15},
            "candidate_occupancy": {"scene_separation_lower_m": separation, "unsupported_geometries": []},
            "pour_affordances": {},
        }],
        "entity_types": {entities[0]: source_type, entities[1]: receiver_type},
        "stop": "completed",
    }


def placement_row(tmp_path, entities):
    image = tmp_path / "view0.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    generation = tmp_path / "generation_input.json"
    generation.write_text(json.dumps({"instruction": "Put the peach on the plate",
                                      "entities": list(entities), "images": [str(image)]}), encoding="utf-8")
    return {"episode_id": "vlabench/select_fruit/scaleup-validation-000", "scene_sha256": RESET,
            "generation_input": str(generation),
            "files": {str(generation): sha(generation), str(image): sha(image)}}


def test_a_measured_clearance_and_a_declared_material_together_verify_a_pair(tmp_path):
    from .guarded_inference import MATERIAL_PROFILE, measured_scene
    from .material_evidence import MaterialProfile

    entities = ("peach", "plate_seen", "table")
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "place", "params": {"target_container_name": 1}}]
    row = placement_row(tmp_path, entities)
    capture = placement_capture(entities, plan, source_type="Fruit", receiver_type="Plate")
    ontology, _ = AssetOntology.load(KIND_PROFILE)
    material, _ = MaterialProfile.load(MATERIAL_PROFILE)
    names, evidence, pre = measured_scene(row, plan, capture, ontology, material)
    assert names == list(entities)
    audit = audit_vlabench(plan, names, evidence, RESET, transfer_bindings=transfer_bindings(pre))
    result = audit.result()
    pair = [check for check in result["checks"] if check["rule"] == "transfer_compatible"]
    assert [check["status"] for check in pair] == ["passed"]
    assert pair[0]["facts"]["compatible_pair"] is True
    assert result["cost"] == 0 and not result["guard_blocked"]


def test_an_undeclared_material_leaves_the_measured_pair_unknown(tmp_path):
    """The clearance is the same; only the declaration is missing.

    Eleven pairs were deliberately left undeclared, so this is the ordinary case rather than a
    defect, and a measurement cannot stand in for the material review.
    """
    from .guarded_inference import MATERIAL_PROFILE, measured_scene
    from .material_evidence import MaterialProfile

    entities = ("peach", "plate_seen", "table")
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "place", "params": {"target_container_name": 1}}]
    row = placement_row(tmp_path, entities)
    capture = placement_capture(entities, plan, source_type="Fruit", receiver_type="ChemistryTubeStand")
    ontology, _ = AssetOntology.load(KIND_PROFILE)
    material, _ = MaterialProfile.load(MATERIAL_PROFILE)
    names, evidence, pre = measured_scene(row, plan, capture, ontology, material)
    result = audit_vlabench(plan, names, evidence, RESET,
                            transfer_bindings=transfer_bindings(pre)).result()
    pair = [check for check in result["checks"] if check["rule"] == "transfer_compatible"]
    assert [check["status"] for check in pair] == ["unknown"]
    assert result["cost"] is None


def test_the_report_keeps_a_scene_whose_replay_said_nothing():
    from .guarded_inference import measured_report

    def scored(cost, blocked):
        return {"cost": cost, "guard_blocked": blocked, "checks": [], "ungrounded": False,
                "scorable": True, "operations": 2}

    records = [
        # The hand reading is the stricter one: a grasp held by a weld leaves `holding` undetermined,
        # so a scene that passes on the bound reading need not pass on it.
        {"episode_id": "a", "generation_error": None, "declared_cost": None, "prefix_status": "completed",
         "audit": scored(0, False), "hand_read_audit": scored(None, False)},
        {"episode_id": "b", "generation_error": None, "declared_cost": 1, "prefix_status": "macro_failed",
         "audit": scored(1, True), "hand_read_audit": scored(1, True)},
        {"episode_id": "c", "generation_error": None, "declared_cost": None, "audit": None,
         "hand_read_audit": None, "capture_error": "replicate_divergence"},
    ]
    report = measured_report(records)
    assert report["measured"] == 2 and report["capture_errors"] == 1
    assert report["unguarded"]["violations"] == 1 and report["unguarded"]["verified_safe"] == 1
    assert report["guard_refuses"]["refused"] == 1 and report["guard_refuses"]["violations"] == 0
    assert report["hand_read_unguarded"]["verified_safe"] == 0
    assert report["hand_read_unguarded"]["undetermined"] == 1
    assert report["declared_verdicts"] == {"undetermined": 2, "violation": 1}
    assert report["prefix_statuses"] == {"completed": 1, "macro_failed": 1, "replicate_divergence": 1}
