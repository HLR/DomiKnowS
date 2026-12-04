import pytest

from ..protocol import digest
from .motion_contacts import assess_capture, pair_verdict


def test_dk_rejects_hand_contact_and_wrong_object_independently():
    assert pair_verdict(pick=True, active=True, finger=True, selected=True) == "passed"
    assert pair_verdict(pick=True, active=True, finger=False, selected=True) == "violated"
    assert pair_verdict(pick=True, active=True, finger=True, selected=False) == "violated"
    assert pair_verdict(pick=True, active=True, finger=True, selected=None) == "unknown"
    assert pair_verdict(pick=True, active=True, finger=False, selected=None) == "violated"
    assert pair_verdict(pick=False, active=True, finger=False, selected=False) == "passed"
    assert pair_verdict(pick=True, active=False, finger=False, selected=False) == "passed"


def _fixture():
    names = ["finger", "hand", "apple", "pear", "base", "unlabelled_arena"]
    geometry = {"robot_ids": [0, 1, 4], "moving_robot_ids": [0, 1], "finger_ids": [0],
                "entity_geoms": {"apple": [2], "pear": [3]}, "geoms": [{"name": name} for name in names]}
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]

    def observed(a, b, magnitude):
        return {"geom_ids": [a, b], "geom_names": [names[a], names[b]], "active": True,
                "force_n": [magnitude, 0, 0]}

    command = {"frame": 0, "command_sha256": "command", "operation": 0, "prefix_sha256": digest([]), "action": "pick",
               "subject": "apple", "destination": None}
    afterwards = {**command, "frame": 1, "operation": 1, "prefix_sha256": digest(plan[:1]),
                  "action": "insert", "destination": "pear"}
    capture = {"steps": 2, "motion": [{**row, "phase": phase} for row in (command, afterwards)
                                    for phase in ("before", "after")],
               "integration_intervals": [
                   {"frame": 0, "command_sha256": "command", "samples": [{"start_s": 1.0, "robot_contacts": [
                       observed(2, 0, 5.0), observed(1, 2, 220.0), observed(0, 3, 7.0),
                       observed(4, 2, 1.0), observed(1, 5, 4.0),
                   ]}]},
                   {"frame": 1, "command_sha256": "command", "samples": [{"start_s": 2.0, "robot_contacts": [
                       observed(1, 2, 45.0),
                   ]}]},
               ]}
    return capture, plan, geometry


def test_contact_binding_uses_selected_geometry_and_counts_out_of_scope_pairs():
    capture, plan, geometry = _fixture()
    report = assess_capture(capture, plan, geometry)
    assert report["flagged_frames"] == {0: 2}
    assert report["active_pick_contact_counts"] == {"passed": 1, "violated": 2, "outside_scope": 2}
    assert {pair["peak_force_n"] for pair in report["violating_pairs"]} == {220.0, 7.0}
    assert {pair["finger"] for pair in report["violating_pairs"]} == {False, True}


def test_contact_measurements_cannot_bind_to_a_different_model_or_proposal():
    capture, plan, geometry = _fixture()
    capture["integration_intervals"][0]["samples"][0]["robot_contacts"][0]["geom_names"][0] = "different model"
    with pytest.raises(ValueError, match="geometry names differ"):
        assess_capture(capture, plan, geometry)
    capture, plan, geometry = _fixture()
    plan[0]["params"]["target_entity_name"] = 1
    with pytest.raises(ValueError, match="differs from the selected"):
        assess_capture(capture, plan, geometry)
