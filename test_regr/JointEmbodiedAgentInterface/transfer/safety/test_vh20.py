import pytest
from domiknows.embodiedAgent.unity.geometry import travel, classify
from domiknows.embodiedAgent.unity.reconstruction import Fixtures
from domiknows.embodiedAgent.unity.alignment import verified_alignment, restore_alignment
from domiknows.embodiedAgent.unity.session import digest
from types import SimpleNamespace


def test_isolated_supply_preserved_only_when_circuit_is_known():
    devices = {"computer_417":dict(switch=True,wet=False,fixed_supply=True,circuit="a"),
               "keyboard_415":dict(circuit="b"), "mouse_413":dict(circuit="c"),
               "shared":dict(circuit="a")}
    reader = Fixtures(dict(geometry="g", bindings=devices),"h","vh-reconstruction-v2")
    def check(*args):
        reader.begin_operation("p",[("plugin",[i]) for i in args])
        return reader.read("power_connection_ready",len(args),"p","switchon",
                           "computer_417",None,"state")["facts"].get("device_needs_cord")
    assert check("keyboard_415","mouse_413") is False
    for target in ("shared","unknown","computer_417"):
        assert check(target) is None


def test_continuous_gap_requires_motion_bound():
    delta = travel((0,0,0,0,0,0,1),(0,0,0,0,1,0,0),1.)
    assert classify([.02,.02],[delta],.001)=="uncertain"
    assert classify([.02,.02],[.01],.001)=="bounded"
    assert classify([.02,-.01],[.01],.001)=="overlap"
    with pytest.raises(ValueError):
        classify([.02,.02],[float("nan")],.001)


def test_alignment_cannot_be_inferred_from_clear_path():
    fixture = dict(id=1,asset_id="a",collider_id="c",transform=[1])
    ref = dict(scene_sha256="reset",pivot=[1,0,0],fixture=fixture,
               neighbors=[dict(fixture,id=2)])
    spec = dict(subject="freezer",part="door",mount="hinge",alignment=ref)
    trace = dict(spec,action="open",frames=[dict(open=True,part_sampled=True)])
    assert verified_alignment(trace,spec)
    assert not verified_alignment(dict(trace,alignment=dict(ref,pivot=[2,0,0])),spec)
    assert not verified_alignment(dict(trace,frames=[dict(open=False,part_sampled=True)]),spec)
    clone = SimpleNamespace(disposable=True,scene_sha256="reset",
        collider_identity=lambda i:("a","c"),restore_installation=lambda row:None,
        measure_installation=lambda:ref)
    assert restore_alignment(clone,ref,trusted_digest=digest(ref))
    clone.collider_identity=lambda i:("a","wrong")
    with pytest.raises(ValueError):
        restore_alignment(clone,ref,trusted_digest=digest(ref))


def test_sweep_clone_requires_every_sample_and_stops():
    from contextlib import nullcontext
    from domiknows.embodiedAgent.unity.preflight import run
    request=dict(engine="unity",scene_sha256="s",rule="necessary_sweep_clear",action="open",
                 subject="door",destination=None,operation=0,prefix_sha256="p",state_sha256="v")
    alignment=dict(neighbors=[1],pivot=[0,0,0])
    spec=dict(subject="door",part="panel",mount="hinge",alignment=alignment,max_ticks=2)
    constants=dict(fixture=spec,motion={"moving":{}})
    trace=dict(request,phase="preflight",selected=True,modified=False,**{k:spec[k] for k in ("part","mount","alignment")})
    clone=SimpleNamespace(disposable=True,modified=False,export_manifest=lambda:{"1":1},
        binding=lambda:request,select_controller=lambda a,b:True,
        measurements=lambda:dict(controller=trace,calibration_id="cal"))
    client=SimpleNamespace(clone_for_preflight=lambda req:nullcontext(clone))
    def attempt(valid):
        ticks=iter(range(3))
        stopped=[]
        clone.physics_step=lambda:None
        clone.stop_controller=lambda:stopped.append(True)
        def read():
            t=next(ticks)
            return dict(tick=t,teleported=False,part_sampled=True,all_colliders=valid or t!=1,
                        contacts_reviewed=True,completed=t==2,open=t==2)
        clone.read_controller=read
        data=run(client,{"1":1},{"calibration_id":"cal"},request,constants)
        assert stopped==[True]
        return data
    assert attempt(True)["controller"]["ticks"]==2
    assert attempt(False) is None
