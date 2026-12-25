"""Counterexamples for conditional, reset-specific wall contact."""
from copy import deepcopy

import pytest

from domiknows.embodiedAgent.native_assets import component_key
from .receiver_contact import FLASK, PROFILE, TUBE, contact, validate_contact
from .test_planning_measurements import checks, readings


def fixture(solution="NaCl", vessel=FLASK):
    parts = [{"class": "ChemistryTube", "name": solution, "solution": solution, "xml_path": TUBE},
             {"class": "CommonContainer", "name": "flask", "xml_path": vessel}]
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    row = dict(operation=1, prefix_sha256=component_key(plan[:1]), subject=solution,
               destination="flask", action="pour", source="fixture telemetry",
               stream_path=dict(samples_m=[.02, .03], maximum_travel_m=.005),
               dose_ml=[34, 36], capacity_ml=[99, 101], fill_before_ml=[19, 21])
    ctx, data = readings("take_chemistry_experiment", parts, pours=[row],
                         model="stationary metered fixture")
    return dict(components=parts), ctx, data, plan


def test_contact_requires_explicit_fixture_and_only_resolves_wall():
    scene, ctx, data, plan = fixture()
    original = deepcopy(data)
    assert checks(ctx, data, plan)[0]["status"] == "unknown"
    bound = contact(scene, data, profile=PROFILE)
    validate_contact(scene, bound)
    assert data == original
    assert checks(ctx, bound, plan)[0]["status"] == "passed"
    assert bound["pours"][0]["contact"]["basis"] == "class"
    data["pours"][0]["stream_path"]["samples_m"][0] = -.01
    failed = contact(scene, data, profile=PROFILE)
    assert checks(ctx, failed, plan)[0]["status"] == "violated"
    with pytest.raises(ValueError):
        contact(scene, data, profile="native")


@pytest.mark.parametrize("solution,vessel", [("unknown", FLASK), ("NaOH", "other.xml")])
def test_unrated_inputs_stay_unknown(solution, vessel):
    scene, _, data, _ = fixture(solution, vessel)
    assert "material_compatible" not in contact(scene, data, profile=PROFILE)["pours"][0]


@pytest.mark.parametrize("key,value", [("prefix_sha256", "stale"), ("operation", 4),
                                       ("material_compatible", False), ("destination", "other")])
def test_stale_contact_is_rejected(key, value):
    scene, _, data, _ = fixture("HCl")
    bound = contact(scene, data, profile=PROFILE)
    assert bound["pours"][0]["contact"]["basis"] == "individual"
    bound["pours"][0][key] = value
    with pytest.raises((KeyError, ValueError)):
        validate_contact(scene, bound)


def test_refuse_conflicts_and_scene_swaps():
    scene, _, data, _ = fixture()
    data["pours"][0]["material_compatible"] = False
    with pytest.raises(ValueError, match="existing"):
        contact(scene, data, profile=PROFILE)
    scene["components"][0]["solution"] = "different"
    with pytest.raises(ValueError, match="reset"):
        contact(scene, data, profile=PROFILE)

