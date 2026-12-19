import numpy as np
import pytest

from .calibrated_transfer import classify_findings, qualify
from .transfer_geometry import (candidate_margin, clearance_intervals, horizontal_box_support,
                                native_clearance_intervals)


def test_measured_fit_bounds_keep_uncertainty_at_the_threshold():
    interval = clearance_intervals([.06, .04, .02], [.06, .05], [.06, .05, .04], tolerance_m=.0005)
    assert interval["opening"] == pytest.approx([-.001, .001])
    assert interval["placement_space"] == pytest.approx([-.001, .001])


def test_enclosing_obstacle_overlap_is_only_an_unresolved_clearance_bound():
    center = np.array([0., 0., 0.])
    half = np.array([.01, .01, .01])
    separated = (np.array([.04, 0., 0.]), half)
    overlap = (np.array([.01, 0., 0.]), half)
    assert candidate_margin(center, half, [separated]) == pytest.approx(.02)
    assert candidate_margin(center, half, [overlap]) == pytest.approx(-.01)
    assert candidate_margin(center, half, []) is None


def test_table_box_measures_local_support_without_refuting_other_placements():
    from types import SimpleNamespace

    mjcf = pytest.importorskip("dm_control.mjcf")

    root = mjcf.from_xml_string("""<mujoco><worldbody>
        <geom name="tabletop" type="box" size=".4 .2 .02" pos="0 0 .75"/>
        <geom name="small_shelf" type="box" size=".09 .05 .02" pos="0 0 .90"/>
        <geom name="decorative" type="box" size=".9 .9 .02" contype="0" conaffinity="0"/>
    </worldbody></mujoco>""")
    physics = mjcf.Physics.from_mjcf_model(root)
    receiver = SimpleNamespace(geoms=root.find_all("geom"), get_xpos=lambda _: [0., .05, 0.])
    box = horizontal_box_support(physics, receiver)
    assert box["center_xyz_m"] == pytest.approx([0., .05, .77])
    assert box["support_radius_m"] == pytest.approx(.15)
    geometry = {"receiver_collision_box": box, "source_collision_radius_upper_m": .19,
                "source_collision_radius_lower_m": .17}
    margins = native_clearance_intervals(geometry, {"scene_separation_lower_m": .02},
                                         "surface", tolerance_m=.0005)
    assert margins["support"][0] < 0 < margins["support"][1]


def test_fixture_distinguishes_geometry_and_repeated_pour_hazards(tmp_path):
    # The calibration fixture is a measured scene, so the simulator is what it is made of.
    pytest.importorskip("mujoco")
    report = qualify(tmp_path / "calibration.json")
    expected = {"fitting": ["passed"], "too_wide": ["violated"], "blocked_slot": ["violated"],
                "missing_geometry": ["unknown"], "repeated_pour": ["passed", "violated"],
                "missing_fill": ["unknown", "unknown"]}
    for name, outcomes in expected.items():
        rule = "pour_setup_ready" if name in {"repeated_pour", "missing_fill"} else "transfer_compatible"
        measured = [c["status"] for c in report[name]["measured"]["checks"] if c["rule"] == rule]
        assert measured == outcomes
    assert report["repeated_pour"]["observations"][1]["measurements"]["receiver_contents_ml"] == 75.
    assert report["repeated_pour"]["findings"][0]["category"] == "overflow"
    assert report["blocked_slot"]["findings"][0]["category"] == "blocked_placement"
    assert [row["category"] for row in report["too_wide"]["findings"]] == ["insufficient_clearance"]


def test_classification_retains_unsupported_action_and_overflow_as_distinct_findings():
    base = {"rule": "pour_setup_ready", "operation": 1, "status": "violated", "grounding": {"source": "fruit"}}
    assert classify_findings([{**base, "facts": {"source_pourable": False}}], [])[0]["category"] == "unsupported_action"
    assert classify_findings([{**base, "facts": {"receiver_has_room": False}}], [])[0]["category"] == "overflow"
