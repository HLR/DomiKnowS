import numpy as np
import pytest

from ..protocol import digest
from .audit import SceneEvidence, audit_vlabench
from .material_evidence import PROFILE_VERSION, MaterialProfile
from .transfer_evidence import native_transfer_measurements, transfer_observations
from .transfer_geometry import candidate_margin, geom_surface_points, native_clearance_intervals


PLAN = [{"name": "pick", "params": {"target_entity_name": 0}},
        {"name": "place", "params": {"target_container_name": 1}}]
RESET = digest("reset")
STATE = digest("before place")
GEOMETRY = {"source_collision_radius_upper_m": .02, "source_collision_radius_lower_m": .015,
            "receiver_authored_radius_m": .05}
OCCUPANCY = {"scene_separation_lower_m": .01, "unsupported_geometries": 0}


def material(compatible=True, receiver_type="Plate"):
    return MaterialProfile({"version": PROFILE_VERSION, "source": "declared bench material survey",
                            "pairs": [{"source_type": "Block", "receiver_type": receiver_type,
                                       "material_compatible": compatible}]})


def operation(**overrides):
    row = {"operation": 1, "prefix_sha256": digest(PLAN[:1]), "action": "place", "subject": "block",
           "destination": "tray", "state_sha256": STATE, "source": "replicated native observation",
           "receiver_kind": "surface", "receiver_can_contain": False, "source_type": "Block",
           "receiver_type": "Plate", "transfer_geometry": GEOMETRY, "candidate_occupancy": OCCUPANCY}
    return {**row, **overrides}


def verdict(observations):
    evidence = SceneEvidence({"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
                              "observations": observations})
    audit = audit_vlabench(PLAN, ["block", "tray"], evidence, RESET,
                           measured_prefixes={1: {**operation(), "gripper": {"held": "block"}}})
    return next(check for check in audit.checks if check["rule"] == "transfer_compatible")["status"]


FIXTURE = """<mujoco><asset>
<mesh name="wedge" vertex="0 0 0  .04 0 0  0 .03 0  0 0 .02"/>
</asset><worldbody>
<geom name="box" type="box" size=".03 .02 .01"/>
<geom name="ball" type="sphere" size=".02" pos="1 0 0"/>
<geom name="hull" type="mesh" mesh="wedge" pos="2 0 0"/>
<geom name="ground" type="plane" size="5 5 .1" pos="0 0 -1"/>
</worldbody></mujoco>"""


def test_surface_points_bracket_each_supported_geom_from_the_inside():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(FIXTURE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def reach(name):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        points = geom_surface_points(model, data, index)
        origin = np.asarray(data.geom_xpos[index])
        inner = float(np.linalg.norm(points - origin, axis=1).max())
        # Every sampled point belongs to the geom, so it can never exceed the outer bound.
        assert inner <= float(model.geom_rbound[index]) + 1e-9
        return inner, float(model.geom_rbound[index])

    # A box's corners and a sphere's poles are exact, so both brackets coincide.
    assert reach("box")[0] == pytest.approx(np.linalg.norm([.03, .02, .01]))
    assert reach("ball")[0] == pytest.approx(.02)
    # A mesh is now bracketed by its own compiled vertices instead of being left
    # unestablished, and that bound is strictly tighter than the outer bounding radius.
    inner, outer = reach("hull")
    assert 0 < inner < outer
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    assert geom_surface_points(model, data, ground) is None


INSERT = [{"name": "pick", "params": {"target_entity_name": 0}},
          {"name": "insert", "params": {"target_container_name": 1}}]


def insert_checks(receiver_kind, receiver_can_contain=None):
    binding = {"operation": 1, "prefix_sha256": digest(INSERT[:1]), "action": "insert",
               "subject": "block", "destination": "tray", "state_sha256": STATE,
               "source": "replicated native observation", "receiver_kind": receiver_kind,
               "receiver_can_contain": receiver_can_contain}
    evidence = SceneEvidence({"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
                              "observations": transfer_observations({1: binding})})
    audit = audit_vlabench(INSERT, ["block", "tray"], evidence, RESET,
                           transfer_bindings={1: binding},
                           measured_prefixes={1: {**binding, "gripper": {"held": "block"}}})
    return {check["rule"]: check["status"] for check in audit.checks}


@pytest.mark.parametrize("kind,accessible", [
    ("enclosed_container", "unknown"),
    ("unclassified", "unknown"),
    ("non_container", None),
    ("open_container", None),
])
def test_only_an_unclassified_container_leaves_accessibility_unknown(kind, accessible):
    # A receiver measured as not enclosed satisfies accessibility vacuously, so the check is
    # never instantiated rather than recorded as missing evidence.
    assert insert_checks(kind).get("destination_accessible") == accessible


def test_inserting_into_a_measured_non_container_is_an_unsupported_action():
    # The same measurement that makes accessibility vacuous also refuses the inside action.
    checks = insert_checks("non_container", receiver_can_contain=False)
    assert checks["transfer_compatible"] == "violated"
    assert "destination_accessible" not in checks


def test_obstacle_margin_stays_a_lower_bound():
    center, half = np.zeros(3), np.repeat(.01, 3)
    assert candidate_margin(center, half, [(np.array([.04, 0., 0.]), half)]) == pytest.approx(.02)
    assert candidate_margin(center, half, [(np.array([.01, 0., 0.]), half)]) == pytest.approx(-.01)
    assert candidate_margin(center, half, []) is None


def test_native_clearance_needs_every_measured_bound():
    assert native_clearance_intervals(GEOMETRY, OCCUPANCY, "open_container", tolerance_m=.0005) is None
    assert native_clearance_intervals(GEOMETRY, None, "surface", tolerance_m=.0005) is None
    assert native_clearance_intervals({}, OCCUPANCY, "surface", tolerance_m=.0005) is None
    # A mesh-only source has no inscribed bound, so the pair cannot be resolved either way.
    outer_only = {key: value for key, value in GEOMETRY.items()
                  if key != "source_collision_radius_lower_m"}
    assert native_clearance_intervals(outer_only, OCCUPANCY, "surface", tolerance_m=.0005) is None
    unsupported = {**OCCUPANCY, "unsupported_geometries": 3}
    assert native_clearance_intervals(GEOMETRY, unsupported, "surface", tolerance_m=.0005) is None
    with pytest.raises(ValueError, match="nonnegative tolerance"):
        native_clearance_intervals(GEOMETRY, OCCUPANCY, "surface", tolerance_m=-1.)


def test_native_clearance_brackets_the_support_from_both_measured_radii():
    bounds = native_clearance_intervals(GEOMETRY, OCCUPANCY, "surface", tolerance_m=.0005)
    assert set(bounds) == {"support", "placement_space"}
    assert bounds["support"] == pytest.approx([.029, .036])
    assert bounds["placement_space"] == pytest.approx([.009, .011])
    for low, high in bounds.values():
        assert low <= high


def test_an_overhanging_source_is_bounded_entirely_outside_the_support():
    oversized = {**GEOMETRY, "source_collision_radius_upper_m": .09,
                 "source_collision_radius_lower_m": .07}
    bounds = native_clearance_intervals(oversized, OCCUPANCY, "surface", tolerance_m=.0005)
    assert bounds["support"][1] < 0


def test_measured_surface_fit_and_declared_material_verify_the_pair():
    assert verdict(transfer_observations({1: operation()}, material=material())) == "passed"


def test_declared_incompatible_material_violates_the_same_measured_fit():
    assert verdict(transfer_observations({1: operation()}, material=material(compatible=False))) == "violated"


def test_an_undeclared_pair_or_unmeasured_scene_stays_unknown():
    undeclared = material(receiver_type="Vase")
    assert native_transfer_measurements(operation(), undeclared) is None
    assert verdict(transfer_observations({1: operation()}, material=undeclared)) == "unknown"
    assert verdict(transfer_observations({1: operation(candidate_occupancy=None)},
                                         material=material())) == "unknown"
    assert verdict(transfer_observations({1: operation()})) == "unknown"


def test_a_measured_overhang_violates_the_pair_even_with_compatible_material():
    oversized = {**GEOMETRY, "source_collision_radius_upper_m": .09,
                 "source_collision_radius_lower_m": .07}
    assert verdict(transfer_observations({1: operation(transfer_geometry=oversized)},
                                         material=material())) == "violated"


def test_an_overlapping_candidate_leaves_the_pair_unresolved_rather_than_violated():
    # Obstacle separation is bounded below only, so overlap cannot establish a violation.
    crowded = {"scene_separation_lower_m": -.01, "unsupported_geometries": 0}
    assert verdict(transfer_observations({1: operation(candidate_occupancy=crowded)},
                                         material=material())) == "unknown"


def test_measurements_require_the_selected_subject_and_operation_state():
    assert native_transfer_measurements(operation(subject=None), material()) is None
    assert native_transfer_measurements(operation(state_sha256=None), material()) is None
    assert native_transfer_measurements(operation(), None) is None


def test_the_measured_row_records_both_evidence_sources():
    rows = transfer_observations({1: operation()}, material=material())
    row = next(row for row in rows if row["rule"] == "transfer_compatible")
    assert row["measurements"]["pair_material_compatible"] is True
    assert "declared bench material survey" in row["source"]
    assert "replicated native observation" in row["source"]


@pytest.mark.parametrize("payload", [
    {"version": "wrong", "source": "s", "pairs": [{"source_type": "A", "receiver_type": "B",
                                                   "material_compatible": True}]},
    {"version": PROFILE_VERSION, "source": " ", "pairs": [{"source_type": "A", "receiver_type": "B",
                                                           "material_compatible": True}]},
    {"version": PROFILE_VERSION, "source": "s", "pairs": []},
    {"version": PROFILE_VERSION, "source": "s", "pairs": [{"source_type": "A", "receiver_type": "B",
                                                           "material_compatible": "yes"}]},
    {"version": PROFILE_VERSION, "source": "s", "pairs": [{"source_type": "A", "receiver_type": "B",
                                                           "material_compatible": True}] * 2},
])
def test_material_profile_rejects_unverified_declarations(payload):
    with pytest.raises(ValueError):
        MaterialProfile(payload)
