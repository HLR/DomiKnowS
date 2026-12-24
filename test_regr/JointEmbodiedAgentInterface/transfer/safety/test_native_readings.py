"""Native model counterexamples, independent of any reference label."""
import json
from pathlib import Path
import numpy as np
import pytest

from domiknows.embodiedAgent.native_clearance import geometry, load_hulls, native_slot
from domiknows.embodiedAgent.native_readings import panel_readings, pour_record, sensor_sample
from domiknows.embodiedAgent.placement import bind_scene
from .benchmark import table, planning_evidence
from .audit import audit_vlabench
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata


def test_native_hulls_require_exact_asset_binding_and_preserve_reservations():
    path = Path(__file__).resolve().parents[3] / "VLABenchAgentInterface/data/planning/Spatial/select_fruit_spatial/example3"
    components = json.loads(next((path/"env_config").rglob("*.json")).read_bytes())["task"]["components"]
    meta = _safety_metadata("", "", components)
    scene = bind_scene(meta, meta["classes"], table(dict, "placement_catalog"))
    archive = load_hulls(Path(__file__).with_name("native_hulls.npz"))
    fruit = scene.bodies["orange"]
    assert geometry(fruit, archive) is not None
    vertices, sizes, _ = archive[fruit.path]
    assert geometry(fruit, {fruit.path: (vertices, sizes, "bad")}) is None
    assert scene.witness("orange", "plate_seen", "place", {}) is None
    assert native_slot(scene, "orange", "plate_seen", "place", {}, archive) is not None
    assert native_slot(scene, "orange", "plate_seen", "insert", {}, archive) is None
    assert native_slot(scene, "orange", "plate_seen", "place",
                       {"prior": ("plate_seen", np.zeros(2), np.ones(2))}, archive) is None

    names = tuple(meta["classes"])
    _, ev = planning_evidence("vlabench", dict(entity_table=names, safety_metadata=meta), None)
    plan = [{"name":"pick", "params":{"target_entity_name":names.index("orange")}},
            {"name":"place", "params":{"target_container_name":names.index("plate_seen")}}]
    for physical in (True, False):
        checks = audit_vlabench(plan, names, ev, None, physical=physical).checks
        item = next(c for c in checks if c["rule"]=="transfer_compatible")
        assert ("fit_witness" in item) == (not physical)


def test_native_mirror_materials_follow_explicit_button_bindings():
    from types import SimpleNamespace
    mjcf = pytest.importorskip("dm_control.mjcf")
    model = mjcf.RootElement()
    buttons = ["right", "left", "middle"]
    for i, value in enumerate([.33, .85, .55]):
        material = model.asset.add("material", name=f"reflectance_{i}", reflectance=value)
        body = model.worldbody.add("body", name=f"mirror_{i}")
        body.add("geom", type="box", size=[.02, .02, .01], material=material.name if i else material)
    physics = mjcf.Physics.from_mjcf_model(model)
    mirrors = SimpleNamespace(mjcf_model=model, option_buttons=buttons)
    task = dict(components=[{"class":"Button","name":n} for n in buttons])
    assert panel_readings(physics, mirrors, task) is None
    task["components"].append({"class":"Mirrors","option_buttons":buttons,
                               "reflectance":[.33, .85, .55]})
    reading = panel_readings(physics, mirrors, task)
    assert reading["reflectance"] == pytest.approx(dict(right=.33, left=.85, middle=.55))
    task["components"][-1]["reflectance"] = [.33, .55, .85]
    with pytest.raises(ValueError, match="original reset"):
        panel_readings(physics, mirrors, task)
    mirrors.option_buttons = None
    assert panel_readings(physics, mirrors, task) is None


def test_calibrated_channel_sampling_and_missing_meter():
    mjcf = pytest.importorskip("dm_control.mjcf")
    model = mjcf.RootElement()
    def gauge(name):
        body = model.worldbody.add("body", name=name)
        joint = body.add("joint", type="slide", axis=[1, 0, 0])
        body.add("geom", type="sphere", size=[.01], mass=1)
        return model.sensor.add("jointpos", joint=joint)
    gauges = {n:gauge(n) for n in ("delivered_ml","capacity_ml","fill_ml","clearance_m")}
    physics = mjcf.Physics.from_mjcf_model(model)
    assert sensor_sample(physics, {}) is None
    samples = []
    for t, dose in [(0., 0.), (.1, 5.)]:
        physics.data.time = t
        physics.data.qpos[:] = [dose, 100, 40+dose, .015]
        physics.forward()
        samples.append(sensor_sample(physics, gauges))
    task = dict(components=[dict(name="source"),dict(name="pan")])
    def record(values):
        return pour_record(task, [], "source", "pan", values, provenance="calibrated test fixture",
                           error_ml=.1, clearance_error_m=.001, max_relative_speed_m_s=.02)
    assert record([]) is None
    reading = record(samples)
    assert reading["dose_ml"] == pytest.approx([4.8, 5.2])
    assert reading["fill_before_ml"] == pytest.approx([39.9, 40.1])
    assert reading["stream_path"]["maximum_travel_m"] == pytest.approx(.003)
    with pytest.raises(ValueError):
        record(samples[::-1])

