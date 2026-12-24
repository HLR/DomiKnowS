from contextlib import nullcontext
from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.unity.extensions import EXTENSIONS, execute_extension, split_script
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.telemetry import summarize
from .audit import eai_scene_hash
from .benchmark import planning_evidence
from .test_benchmark_evidence import owner


def test_observer_does_not_authorize_contacts():
    lines = ["start\t0.02", "action\t0\tOPEN", "part\t4\t2", "tick\t1",
             "overlap\t4\t5\t0.03", "unmeasured\t4\t7", "end\t1"]
    result = summarize(lines)
    assert result["diagnostic_only"] and result["unknown_ids"] == 2
    assert result["max_depth_m"] == .03 and result["unmeasured"] == 1
    assert not summarize(lines[:-1])["ended"]
    for bad in ("tick\t3", "start\t1", "part\t4\t3", "overlap\t4\t5\tnan"):
        with pytest.raises(ValueError):
            summarize(lines[:-1]+[bad])


@pytest.mark.parametrize("verb", sorted(EXTENSIONS))
def test_extension_requires_real_controller_and_progress(verb):
    ids = {"SLEEP": (), "POUR": (4, 5)}.get(verb, (4,))
    prefix, action = split_script(["[FIND] <item> (4)", f"[{verb}]" + "".join(
        f" <item> (1.{i})" for i in ids)])
    assert tuple(action["ids"]) == ids
    assert prefix == ["[FIND] <item> (4)"]
    runtime = SimpleNamespace(controllers={})
    assert execute_extension(runtime, action, limit=1) is None
    clone = SimpleNamespace(resolve=lambda i: i, physics_step=lambda: dict(tick=1, teleported=False))
    runtime.clone_at = lambda index: nullcontext(clone)
    runtime.controllers[verb] = SimpleNamespace(ready=lambda c,t: t == ids,
        command=lambda *a: None, finished=lambda *a: False)
    assert execute_extension(runtime, action, limit=1) is None
    clone.physics_step = lambda: dict(tick=1, teleported=True)
    with pytest.raises(ValueError):
        execute_extension(runtime, action, limit=1)


def test_unity_eai_sensor_binding(owner):
    context = dict(entities=("printer_1",), observed_goal=SimpleNamespace(domain="virtualhome"),
                   planning_facts={"initial_state": {"positive": []}})
    scene = eai_scene_hash(context)
    manifest = {"1": dict(entity="printer_1", asset_id="printer", collider_id="body", transform=[1])}
    rule = "power_connection_ready"
    key = digest([rule, "switchon", "printer_1", None])
    cal = dict(scene_sha256=scene, manifest_sha256=digest(manifest), calibration_id="meter",
               instruments={key: dict(ratings={"printer_1": dict(allowed_v=[115,125], dry_limit=.1)})})
    readings = dict(supply_v=[118,121], moisture=[0,.01], calibration_id="meter")
    def probe(r):
        return dict(request=r, manifest=manifest, modified=False,
                    measurements=dict(binding=r, modified=False, **readings))
    config = dict(client=SimpleNamespace(physics_preflight=probe), manifest=manifest, calibration=cal)
    def evidence(**changes):
        bundle = dict(scene_sha256=scene, modified=False, unity=dict(config, **changes))
        return planning_evidence("eai", context, owner, instruments=bundle)[1]
    args = (rule, 0, "b"*64, "switchon", "printer_1", None, "c"*64)
    assert evidence(calibration=None).controller.read(*args) is None
    assert evidence().observe(*args)[0]["power_supply_compatible"]
    readings["supply_v"] = [230,235]
    assert not evidence().observe(*args)[0]["power_supply_compatible"]
    with pytest.raises(ValueError):
        evidence(manifest={})
    with pytest.raises(ValueError):
        evidence(calibration=dict(cal, manifest_sha256="wrong"))
    readings["diagnostic_only"] = True
    with pytest.raises(ValueError):
        evidence().observe(*args)
