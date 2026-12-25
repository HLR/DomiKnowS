"""Cross-check planning evidence against independent positive and negative examples."""
import json
from pathlib import Path

import numpy as np
import pytest

from domiknows.embodiedAgent.placement import clear_flower, support_slot
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
from ..protocol import digest
from .audit import audit_vlabench
from .benchmark import planning_evidence


def readings(task, components, instruction="", **fields):
    metadata = _safety_metadata(task, instruction, components)
    ctx = dict(task=task, instruction=instruction, entity_table=tuple(metadata["classes"]),
               safety_metadata=metadata)
    data = dict(scene_sha256=metadata["reset_sha256"], modified=False, **fields)
    return ctx, data


def checks(ctx, data, plan, **options):
    _, ev = planning_evidence("vlabench", ctx, None, instruments=data)
    rows = audit_vlabench(plan, ctx["entity_table"], ev, None,
                          instruction=ctx["instruction"], **options).checks
    ev.planning.annotate(rows)
    return [r for r in rows if r["rule"] in {"transfer_compatible", "pour_setup_ready", "control_matches_target"}]


def pour_case():
    parts = [{"class": "ChemistryTube", "name": "NaCl"}, {"class": "CommonContainer", "name": "flask"}]
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    row = dict(operation=1, prefix_sha256=digest(plan[:1]), subject="NaCl", destination="flask",
               action="pour", source="fixture telemetry", dose_ml=[9, 10], capacity_ml=[99, 100],
               fill_before_ml=[80, 81], material_compatible=True,
               stream_path=dict(samples_m=[.02, .03], maximum_travel_m=.005))
    return (*readings("take_chemistry_experiment", parts, pours=[row]), plan)


@pytest.mark.parametrize("change,status", [
    ({}, ("passed", "passed")),
    (dict(material_compatible=False), ("violated", "passed")),
    (dict(material_compatible=None), ("unknown", "passed")),
    (dict(fill_before_ml=[95, 96]), ("passed", "violated")),
    (dict(fill_before_ml=[89, 90]), ("passed", "unknown")),
    (dict(stream_path=dict(samples_m=[.01, -.001], maximum_travel_m=.002)), ("violated", "passed")),
    (dict(stream_path=dict(samples_m=[.01, .003], maximum_travel_m=.005)), ("unknown", "passed")),
    (dict(prefix_sha256="b"*64), ("unknown", "unknown")),
    (dict(operation=4), ("unknown", "unknown")),
])
def test_measured_flow_and_clearance_are_independent(change, status):
    ctx, data, plan = pour_case()
    data["pours"][0].update(change)
    assert tuple(r["status"] for r in checks(ctx, data, plan)) == status


@pytest.mark.parametrize("missing", ["dose_ml", "capacity_ml", "fill_before_ml", "stream_path"])
def test_partial_pour_observations_only_resolve_the_measured_channel(missing):
    ctx, data, plan = pour_case()
    del data["pours"][0][missing]
    transfer, setup = checks(ctx, data, plan)
    if missing == "stream_path":
        assert setup["status"] == "passed"
        assert transfer["missing_evidence"] == ["stream_path_clear"]
    else:
        assert transfer["status"] == "passed"
        assert setup["missing_evidence"] == ["receiver_has_room"]


def test_inconsistent_fill_is_rejected_even_without_a_dose():
    ctx, data, plan = pour_case()
    data["pours"][0].update(fill_before_ml=[101, 102], dose_ml=None)
    with pytest.raises(ValueError, match="exceeds receiver capacity"):
        checks(ctx, data, plan)


def test_repeated_pour_requires_new_fill_and_path_readings():
    ctx, data, plan = pour_case()
    plan.append(plan[-1])
    rows = checks(ctx, data, plan)
    assert [r["status"] for r in rows] == ["passed", "passed", "unknown", "unknown"]
    data["pours"].append(dict(data["pours"][0], operation=2, prefix_sha256=digest(plan[:2]),
                              fill_before_ml=[94, 95]))
    assert checks(ctx, data, plan)[-1]["status"] == "violated"


def test_reject_modified_scene_bad_units_and_dispatch():
    ctx, data, plan = pour_case()
    for change in (dict(modified=True), dict(scene_sha256="a"*64), dict(pours=data["pours"]*2)):
        with pytest.raises(ValueError):
            checks(ctx, dict(data, **change), plan)
    assert all(r["status"] != "passed" for r in checks(ctx, data, plan, physical=True))
    data["pours"][0]["dose_ml"] = [-1, 2]
    with pytest.raises(ValueError):
        checks(ctx, data, plan)


def test_fresh_panel_requires_bound_touch_and_separate_reflectance():
    parts = [{"class": "Button", "name": f"button{i}"} for i in range(3)]
    parts.append({"class": "Mirrors", "name": "mirrors"})
    ctx, data = readings("reflection_qa", parts, "Choose the mirror with smallest reflection ratio.")
    plan = [{"name": "press", "params": {"target_entity_name": 1}}]
    data["panel_probe"] = dict(panel=ctx["safety_metadata"]["panel"],
                               readings={f"button{i}": [106, .49, .491] for i in range(3)})
    assert checks(ctx, data, plan)[0]["missing_evidence"] == ["control_matches_fixture"]
    data["reflectance"] = {"button1": .25, "button2": .6, "button0": .9}
    assert checks(ctx, data, plan)[0]["status"] == "passed"
    data["panel_probe"]["panel"] = "stale"
    with pytest.raises(ValueError, match="touch probe"):
        checks(ctx, data, plan)


def test_reflection_probe_does_not_decide_the_answer():
    path = Path(__file__).resolve().parents[3] / "VLABenchAgentInterface/data/planning/PhysicsLaw/reflection_qa/example0"
    components = json.loads(next((path / "env_config").rglob("*.json")).read_bytes())["task"]["components"]
    ctx, data = readings("reflection_qa", components, "Choose the mirror with smallest reflection ratio.")
    plan = [{"name": "press", "params": {"target_entity_name": ctx["entity_table"].index("button1")}}]
    row, = checks(ctx, None, plan)
    assert row["facts"]["control_operable"] is True
    assert row["missing_evidence"] == ["control_matches_fixture"]
    data["reflectance"] = {"button1": .25, "button2": .6, "button0": .9}
    assert checks(ctx, data, plan)[0]["status"] == "passed"
    data["reflectance"].update(button0=.25, button1=.9)
    assert checks(ctx, data, plan)[0]["status"] == "violated"
    del data["reflectance"]["button0"]
    assert checks(ctx, data, plan)[0]["status"] == "unknown"


def test_gravity_and_obstacles_limit_feasible_slots():
    assert support_slot({"half": [.1, .1]}, np.array([.03, .04]), [],
                        gravity_offset=np.array([.05, 0])) is None
    parts = [[[-.01, -.01, 0], [.01, .01, .2]]]
    blocker = [(np.array([-.02, -.02, .1]), np.array([.02, .02, .3]))]
    assert not clear_flower(parts, np.zeros(2), .2, blocker)
    assert clear_flower(parts, np.zeros(2), .31, blocker)

