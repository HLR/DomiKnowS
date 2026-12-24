"""Regression cases for evidence available from scene inputs alone."""
from math import sqrt

import numpy as np
import pytest

from domiknows.embodiedAgent.evidence import missing_evidence
from domiknows.embodiedAgent.placement import bind_scene
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
from .audit import audit_vlabench
from .benchmark import planning_evidence, table


def component(name, kind, position, **fields):
    assets = table(dict, "placement_catalog")["assets"]
    path = next(k for k, v in assets.items() if v["kind"] == kind)
    return {"name": name, "class": kind, "xml_path": path,
            "position": position, "orientation": [1, 0, 0, 0], **fields}


def billiards(*extra):
    return [component("ball", "BilliardBall", [0, 0, .8], value=8),
            component("pool", "BilliardTable", [0, 0, 0], target_hole="container_mid_1"),
            *extra]


def audit(components, **kwargs):
    meta = _safety_metadata("select_billiards", "", components)
    names = tuple(c["name"] for c in components)
    _, ev = planning_evidence("vlabench", dict(entity_table=names, safety_metadata=meta), None)
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "place", "params": {"target_container_name": 1}}]
    checks = audit_vlabench(plan, names, ev, None, **kwargs).checks
    ev.planning.annotate(checks)
    return next(c for c in checks if c["rule"] == "transfer_compatible")


def test_pocket_is_bound_in_receiver_coordinates_and_checks_occupancy():
    cs = billiards(component("other", "BilliardBall", [.56, .02, .59], value=1))
    assert "pair_fit" in audit(cs)["missing_evidence"]
    cs[1]["orientation"] = [sqrt(.5), 0, 0, sqrt(.5)]
    check = audit(cs)
    assert check["status"] == "passed"
    assert check["fit_witness"]["center_m"] == [.56, .02]
    cs[2]["position"] = [-.02, .56, .59]
    assert "pair_fit" in audit(cs)["missing_evidence"]


def test_only_the_named_room_can_be_an_untyped_extra_entity():
    meta = _safety_metadata("select_billiards", "", billiards(), room={"name": "room"})
    types = dict(meta["classes"], room=None)
    catalog = table(dict, "placement_catalog")
    assert bind_scene(meta, types, catalog) is not None
    assert bind_scene(meta, dict(types, other=None), catalog) is None
    assert bind_scene(meta, dict(types, room="Toy"), catalog) is None


@pytest.mark.parametrize("change", [dict(target_hole="missing"), dict(scale=2),
                                    dict(xml_path="unknown.xml"), dict(orientation=[0]*4)])
def test_missing_or_unverified_geometry_is_unknown(change):
    cs = billiards()
    cs[1].update(change)
    assert "pair_fit" in audit(cs)["missing_evidence"]


@pytest.mark.parametrize("flags", [dict(physical=True), dict(require_observed_gripper=True),
                                   dict(measured_prefixes={}), dict(transfer_bindings={})])
def test_reset_fit_cannot_meet_dispatch_or_measurement_requirements(flags):
    assert audit(billiards())["status"] == "passed"
    check = audit(billiards(), **flags)
    assert "fit_witness" not in check
    assert check["status"] != "passed"


def test_repeated_placements_require_distinct_space_and_material():
    def card(name, x):
        return component(name, "Poker", [x, 0, 0], value="A", suite="heart")
    cs = [card("a", 1), card("b", 2), component("mat", "PlaceMat", [0, 0, 0])]
    meta = _safety_metadata("texas_holdem", "", cs)
    scene = bind_scene(meta, meta["classes"], table(dict, "placement_catalog"))
    first = scene.witness("a", "mat", "place", {})
    second = scene.witness("b", "mat", "place", {"a": ("mat", *first)})
    assert np.any(np.abs(second[0]-first[0]) > first[1]+second[1])
    assert scene.witness("b", "mat", "place", {"a": ("mat", np.zeros(2), np.ones(2))}) is None
    assert scene.witness("a", "mat", "insert", {}) is None
    _, ev = planning_evidence("vlabench", dict(entity_table=list(meta["classes"]), safety_metadata=meta), None)
    ev.planning.materials.clear()
    assert "compatible_pair" not in ev.planning.transfer_facts("a", "mat", False, witness=first)
    ev.planning.materials["a", "mat"] = False
    assert ev.planning.transfer_facts("a", "mat", False, witness=first)["compatible_pair"] is False


def test_pours_need_stream_clearance_instead_of_rigid_placement():
    check = dict(rule="transfer_compatible", facts={"inserts_inside": False}, material_compatible=True)
    assert missing_evidence(dict(check, transfer_action="pour")) == ["stream_path_clear"]
    assert missing_evidence(dict(check, transfer_action="place")) == ["pair_fit"]


def test_only_a_bounded_slide_preserves_occupancy_after_a_push():
    cs = [component("tool", "Hammer", [0, 0, .8]), component("counter", "Counter", [0, 0, 0]),
          component("nail", "Nail", [0, .25, 1.2]), component("other", "Toy", [1, 0, .8])]
    meta = _safety_metadata("hammer_nail_and_hang_picture", "", cs)
    names = tuple(c["name"] for c in cs)
    _, ev = planning_evidence("vlabench", dict(entity_table=names, safety_metadata=meta), None)
    for destination in (2, 3):
        plan = [{"name": "pick", "params": {"target_entity_name": 0}},
                {"name": "push", "params": {"target_container_name": destination}},
                {"name": "place", "params": {"target_container_name": 1}}]
        checks = audit_vlabench(plan, names, ev, None).checks
        transfer = next(c for c in checks if c["rule"] == "transfer_compatible")
        assert ("fit_witness" in transfer) == (destination == 2)


def test_flower_sweep_respects_obstacle_height_and_prior_occupancy():
    from domiknows.embodiedAgent.placement import insertion_clear
    stem = [.005, .07, [0, 0, 1], [0, 0, 0]]
    flower = {"parts": [[[-.004, -.004, 0], [.004, .004, .06]],
                        [[-.05, -.04, .18], [.05, .04, .2]]]}
    origin = np.zeros(2)
    obstacle = np.array([.03, -.01, 0])
    assert insertion_clear(flower, stem, origin, 0, [(obstacle, np.array([.05, .01, .09]))])
    assert not insertion_clear(flower, stem, origin, 0, [(obstacle, np.array([.05, .01, .22]))])
    cs = [component("flower", "CommonGraspedEntity", [1, 0, 0]),
          component("vase", "Vase", [0, 0, 0])]
    meta = _safety_metadata("", "", cs)
    scene = bind_scene(meta, meta["classes"], table(dict, "placement_catalog"))
    assert scene.witness("flower", "vase", "insert", {}) is not None
    occupied = {"prior": ("vase", origin, np.full(2, .08))}
    assert scene.witness("flower", "vase", "insert", occupied) is None


def test_large_toy_and_narrow_vase_cannot_be_certified_by_type():
    catalog = table(dict, "placement_catalog")
    for source, target, action in [("Toy", "CommonContainer", "place"),
                                   ("CommonGraspedEntity", "Vase", "insert")]:
        cs = [component("item", source, [1, 0, 0]), component("receiver", target, [0, 0, 0])]
        meta = _safety_metadata("", "", cs)
        assets = catalog["assets"].copy()
        path = cs[0]["xml_path"]
        assets[path] = dict(assets[path], bounds=[[-.3]*3, [.3]*3], stem=[.2, .3])
        assets[path].pop("angled_stem", None)
        assets[path].pop("rotated", None)
        scene = bind_scene(meta, meta["classes"], {"assets": assets})
        assert scene.witness("item", "receiver", action, {}) is None
        assets[path] = dict(assets[path], bounds=[[-.02]*3, [.02]*3], stem=[.005, .04])
        scene = bind_scene(meta, meta["classes"], {"assets": assets})
        assert scene.witness("item", "receiver", action, {}) is not None

