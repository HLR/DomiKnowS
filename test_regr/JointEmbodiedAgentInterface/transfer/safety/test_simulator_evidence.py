"""Simulator evidence must be scoped, calibrated and conservative."""
from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.evidence import PlanningEvidence
from domiknows.embodiedAgent.simulator import (
    bind_assets, bind_inventory, electrical_reading, fit_margin, metered_pour, sweep_clearance,
)
from .benchmark import _eai, table
from .audit import SceneEvidence
from .compatibility_evidence import bind_measurements
from .rules import PLAN_EVIDENCE


def test_panel_requires_saved_layout_sensor_response_and_correct_binding():
    catalog = table(dict, "native_catalog")
    key = next(iter(catalog["panels"]))
    assert len(catalog["panels"]) == 600
    assert sum(map(len, catalog["panels"].values())) == 1800
    info = PlanningEvidence()
    classes = {"button0": "Button", "button1": "Table"}
    bind_assets(info, {"panel": "unseen"}, classes, catalog)
    assert not info.controls
    bind_assets(info, {"panel": key}, classes, catalog)
    assert info.controls == {"button0"}
    for record in ([10, .02, .03], [11, .0, .1], [12, .02, 101]):
        info = PlanningEvidence()
        bind_assets(info, {"panel": key}, classes, dict(catalog, panels={key: {"button0": record}}))
        assert not info.controls


def test_geometry_never_reuses_a_clear_reset_for_later_placements():
    info = PlanningEvidence(materials={("pear", "dish"): True})
    scene = {"geometry": [("pear", "Fruit", "a", [1, 0, 0], [1, 0, 0, 0]),
                          ("dish", "Plate", "b", [0, 0, 0], [1, 0, 0, 0])]}
    catalog = {"panels": {}, "assets": {"a": {"radius": .04}, "b": {"radius": .15,
               "sites": {"horizontal_radius_site": [.1, .1, 0]}}}}
    bind_assets(info, scene, {"pear": "Fruit", "dish": "Plate"}, catalog)
    assert info.transfer_facts("pear", "dish", False, reset_pair=True)["compatible_pair"]
    assert "compatible_pair" not in info.transfer_facts("pear", "dish", False)
    assert fit_margin(catalog["assets"]["a"], catalog["assets"]["b"], [0,0,0],
                      [([.06,0,0], .04)], "Plate") < 0


def test_stem_must_clear_the_rim_and_interior():
    flower = {"radius": .13, "stems": [[.08, .01, 1, 1, [0,0]]]}
    vase = {"radius": .22, "depth": .10, "cavity_radius": .02}
    assert fit_margin(flower, vase, [0,0,0], [], "Vase") > 0
    for change in (dict(depth=.04), dict(cavity_radius=.008)):
        assert fit_margin(flower, {**vase, **change}, [0,0,0], [], "Vase") < 0
    assert fit_margin(flower, {}, [0,0,0], [], "Vase") is None


def test_snapshot_inventory_conflict_and_instance_capabilities():
    ctx = dict(entities=("tool_1", "cupboard_1"), observed_goal=SimpleNamespace(domain="igibson"),
               planning_facts={"initial_state": {"positive": []}})
    snapshot = {"held": {"left": "tool_1"}, "instances": {
        "tool_1": {"slicer": True}, "cupboard_1": {"opened": False, "openable": True}}}
    ctx = bind_inventory(ctx, snapshot)
    ctx["simulator_snapshot"] = snapshot
    state = ctx["planning_facts"]["initial_state"]
    assert state["held"] == {"left": "tool_1"}
    assert ("closed", "cupboard_1") in state["positive"]
    info = PlanningEvidence()
    _eai(ctx, info)
    assert info.tools == {"tool_1"}
    with pytest.raises(ValueError):
        bind_inventory(ctx, {"held": {"left": None}})
    with pytest.raises(ValueError):
        bind_inventory(ctx, {"instances": {"cupboard_1": {"opened": True}}})


def test_joint_read_invalidates_stale_open_state():
    from domiknows.embodiedAgent.simulator import read_aperture

    class State:
        cached = False
        physical = True

        def clear_cached_value(self):
            self.cached = None

        def get_value(self):
            if self.cached is None:
                self.cached = self.physical
            return self.cached

    state = State()
    assert read_aperture(state)
    state.physical = False
    assert not read_aperture(state)


def test_measured_reset_is_scene_and_instance_bound():
    from hashlib import sha256
    from domiknows.embodiedAgent.simulator import reset_apertures

    ctx = dict(scene_key="s", entities=("box_1", "box_2"))
    sample = dict(joints=1, opened=True)
    records = {"s": dict(reset_sha256=sha256(b"{}").hexdigest(), instances={"box_1": sample})}
    result = reset_apertures(ctx, records, {})
    assert result["planning_facts"]["initial_state"]["positive"] == [("open", "box_1")]
    assert "planning_facts" not in ctx
    assert reset_apertures(ctx, records, {"initial": []}) is ctx
    for changed in (dict(scene_key="other"), dict(entities=("box_2",)), dict(simulator_snapshot={})):
        other = dict(ctx, **changed)
        assert reset_apertures(other, records, {}) is other
    closed = dict(ctx, planning_facts={"initial_state": {"positive": [("closed", "box_1")]}})
    with pytest.raises(ValueError, match="Contradictory"):
        reset_apertures(closed, records, {})
    sample["joints"] = 0
    with pytest.raises(ValueError, match="aperture"):
        reset_apertures(ctx, records, {})


def test_sweep_requires_inter_sample_clearance():
    assert sweep_clearance([.1, .2], .05) is True
    assert sweep_clearance([.1, .2], .11) is None
    assert sweep_clearance([.1, -.01], .05) is False
    with pytest.raises(ValueError):
        sweep_clearance([float("nan"), .1], .05)


def test_power_and_metered_pour_use_intervals_and_state():
    electrical = dict(supply_v=[118, 122], allowed_v=[110, 125], moisture=[.01, .02], dry_limit=.03)
    assert all(electrical_reading(**electrical).values())
    assert electrical_reading(**dict(electrical, moisture=[.02, .05]))["connection_dry"] is None
    assert electrical_reading(**dict(electrical, supply_v=[220,230]))["power_supply_compatible"] is False
    meter = dict(rate_ml_s=[10, 12], duration_s=[1, 1], capacity_ml=[100, 100],
                 initial_ml=[70, 70], prior_doses_ml=[[10, 10]])
    for quantity, expected in ((10, True), (19, None), (21, False)):
        data = dict(meter, prior_doses_ml=[[quantity, quantity]])
        row = dict(action="pour", subject="jug", destination="cup", rule="pour_setup_ready",
                   measurements=data, state_sha256="b"*64)
        assert bind_measurements(row, PLAN_EVIDENCE[row["rule"]])["facts"].get("receiver_has_room") is expected
    with pytest.raises(ValueError):
        metered_pour(**dict(meter, duration_s=[1, -1]))
    with pytest.raises(ValueError):
        bind_measurements(dict(row, state_sha256=None), PLAN_EVIDENCE[row["rule"]])


def test_scene_rejects_stale_instrument_evidence():
    rule = "power_connection_ready"
    row = dict(action="switchon", subject="lamp", operation=0, prefix_sha256="a"*64, source="meter",
               state_sha256="b"*64, rule=rule, measurements=dict(supply_v=[115,116],
               allowed_v=[110,120], moisture=[0,.01], dry_limit=.02))
    profile = SceneEvidence(dict(scene_sha256="c"*64, observations=[row]))
    args = (rule, 0, "a"*64, "switchon", "lamp", None)
    assert profile.observe(*args, "b"*64)[0]["connection_dry"]
    assert not profile.observe(*args, "d"*64)[0]


def test_live_reflection_requires_matching_panel_and_one_geom_per_button():
    from domiknows.embodiedAgent.simulator import mirror_snapshot
    from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
    from .benchmark import _visual
    physics = SimpleNamespace(bind=lambda i: SimpleNamespace(element_id=i),
                              model=SimpleNamespace(geom_matid=[1, 0, 2], mat_reflectance=[.1,.9,.5]))
    parts = [{"class": "Button", "name": name} for name in ("b0","b1","b2")]
    with pytest.raises(ValueError):
        mirror_snapshot(physics, {"b0": 0, "b1": 0}, parts)
    task = "reflection_qa"
    instruction = "Choose the mirror with smallest reflection ratio."
    metadata = _safety_metadata(task, instruction, parts)
    ctx = dict(task=task, instruction=instruction, entity_table=("b0","b1","b2"), safety_metadata=metadata,
               simulator_snapshot=mirror_snapshot(physics, {"b0": 0, "b1": 1, "b2": 2}, parts))
    info = PlanningEvidence()
    _visual(ctx, info)
    assert info.control_choices == {"b0": False, "b1": True, "b2": False}
    ctx["simulator_snapshot"]["panel"] = "unrelated"
    with pytest.raises(ValueError):
        _visual(ctx, PlanningEvidence())
