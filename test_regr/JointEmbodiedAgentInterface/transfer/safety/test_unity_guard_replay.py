from hashlib import sha256
from types import SimpleNamespace
import pytest
from domiknows.embodiedAgent.unity.prefix import select
from domiknows.embodiedAgent.unity.calibration import convert
from domiknows.embodiedAgent.unity.restore import restore
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.instruments import physical_facts
from domiknows.embodiedAgent.controller import certify
from domiknows.embodiedAgent.unity.telemetry import summarize
from .test_instruments import controller_trace


def test_prefix_no_skipping_or_later_actions():
    script = ["[OPEN] <door> (1)", "[TYPE] <keyboard> (2)", "[CLOSE] <door> (1)"]
    first = dict(index=0, command=script[0])
    last = dict(index=2, command=script[2])
    assert select(script, [first]) == (script[:1], None)
    assert select(script, [last])[0] == script[:1]
    assert select(script, [last], {"TYPE"}) == (script, None)
    with pytest.raises(ValueError):
        select(script, [dict(first, command=script[2])])


def test_bundle_verification(tmp_path):
    graph = {"nodes":[dict(id=1, class_name="lamp")]}
    bundle = tmp_path / "lamp"
    bundle.write_bytes(b"fixture")
    item = dict(class_name="lamp", asset_id="a", collider_id="b", transform=[1], entity="lamp_1",
                bundle="lamp", sha256=sha256(bundle.read_bytes()).hexdigest())
    manifest = dict(graph_sha256=digest(graph), instances={"1":item})
    clone = SimpleNamespace(export_manifest=lambda: {"1":item}, logical_graph=lambda: graph)
    client = SimpleNamespace(restore_clone=lambda *args: clone)
    def run():
        return restore(client,graph,manifest,tmp_path,trusted_digest=digest(manifest))
    assert run() is clone
    bundle.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        run()


def test_calibrated_channel_range():
    spec = dict(range=[0,5], gain=2, offset=1, error=.25)
    settings = dict(channels={"dose_ml":spec})
    assert convert(dict(raw={"dose_ml":2}), settings)["dose_ml"] == [4.75,5.25]
    for raw in ({}, {"dose_ml":6}, {"dose_ml":float("nan")}):
        with pytest.raises(ValueError):
            convert(dict(raw=raw),settings)


def test_rotational_travel_and_uncertainty():
    trace = controller_trace("unity")
    side = dict(speed_m_s=0, angular_rad_s=3, radius_m=1)
    motion = dict(moving=side, obstacle=side, distance_error_m=.001)
    data = convert(dict(controller=trace),dict(motion=motion))
    assert data["controller"]["frames"][1]["travel_m"] == .06
    assert certify(dict(trace,rule="necessary_sweep_clear"),data["controller"]) is None
    trace["frames"][1]["gap_m"] = .001
    assert convert(dict(controller=trace),dict(motion=motion)) is None


def test_wearable_transfer():
    trace = dict(controller_trace("unity","character"), action="puton",
                 attachment_site="head", attachment_verified=True)
    for i, frame in enumerate(trace["frames"]):
        frame.update(worn=i>0, contacts=[])
    data = dict(controller=trace, mode="wearable", site="head", pair=["device","character"],
                body_m=[.15,.16], opening_width_m=[.17,.18], material_compatible=True,site_free=True)
    row = dict(trace,rule="transfer_compatible")
    assert physical_facts(row,data)["compatible_pair"] is True
    assert physical_facts(row,dict(data,site_free=False))["compatible_pair"] is False
    assert physical_facts(row,dict(data,body_m=[.19,.20]))["compatible_pair"] is False
    with pytest.raises(ValueError):
        physical_facts(row,dict(data,site="foot"))


def test_bounds_are_diagnostic_only():
    lines = ["start\t0.02","part\t2\t3","bounds\t2\t0\t0\t0\t1\t1\t1"]
    assert summarize(lines)["bounds"] == 1
    with pytest.raises(ValueError):
        summarize(lines+["bounds\t2\t2\t0\t0\t1\t1\t1"])
