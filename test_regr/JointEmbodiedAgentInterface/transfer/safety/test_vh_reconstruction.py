"""Adversarial checks on planning-only VirtualHome fixture readings."""
import pytest
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction, VERSION, circuit
from domiknows.embodiedAgent.unity.proxies import substitute
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.measurements import power


def fixture(grams=50, wet=False, occupied=False, expanded=True):
    scene = dict(scene="b"*64, graph="c"*64, dose_force_n=grams*.00981, bindings={
        "light_12":dict(switch=True,wet=wet), "cup_4":dict(occupied=occupied), "water_3":{ "switch":False}})
    if expanded:
        scene["geometry"]="d"*64
    loads=[10,50,100,250]
    data=dict(version=VERSION,calibration=dict(grams=loads,force_n=[m*.00981 for m in loads]),
              scenes={"task":scene})
    return dict(profile=data,sha256=digest(data))


def provider(**kw):
    p=Reconstruction(fixture(**kw)).bind("task","b"*64)
    p.begin_operation("p",[])
    return p


def test_binding_and_calibration():
    envelope=fixture()
    with pytest.raises(ValueError):
        Reconstruction(envelope).bind("task","x"*64)
    envelope["profile"]["calibration"]["force_n"][0]=.2
    with pytest.raises(ValueError):
        Reconstruction(envelope)
    envelope["sha256"]=digest(envelope["profile"])
    with pytest.raises(ValueError):
        Reconstruction(envelope)


def test_control_voltage_and_unsafe_bounds():
    args=("power_connection_ready",0,"p","switchon","light_12",None,"state")
    reading=provider().read(*args)
    assert reading["facts"]=={"power_supply_compatible":True,"connection_dry":True}
    assert VERSION in reading["source"]
    assert provider(wet=True).read(*args) is None
    assert provider(expanded=False).read(*args) is None
    bad=circuit([7,8],[.1,.2],[95,105],[.4,.5])
    facts=power("a",dict(bad,ratings={"a":dict(allowed_v=[4.75,5.25],dry_limit=.02)}))
    assert facts["connection_dry"] is False and facts["power_supply_compatible"] is False


def test_volume_is_measured_per_reset_and_never_used_for_placement():
    args=("pour_setup_ready",0,"p","pour","water_3","cup_4","state")
    p=provider()
    assert p.read(*args)["facts"]["receiver_has_room"] is True
    assert provider(grams=200).read(*args)["facts"]["receiver_has_room"] is False
    assert provider(occupied=True).read(*args) is None
    assert p.read("transfer_compatible",*args[1:]) is None
    p.begin_operation("next",[["pour",["cup_4"]]])
    assert p.read(*args) is None
    assert p.read(args[0],1,"next",*args[3:]) is None


def test_substitution_preserves_id_and_never_changes_original():
    g={"nodes":[dict(id=i,class_name="floor_lamp") for i in [3,1000,2000]]}
    text="[FIND] <floor_lamp> (1.1000)"
    scene,cmd,changes=substitute(g,text,["floorlamp"],{"tablelamp": ["a"]})
    assert cmd=="[FIND] <tablelamp> (1.1000)"
    assert set(changes)=={1000}
    assert [n["class_name"] for n in scene["nodes"]]==["floor_lamp","tablelamp","floor_lamp"]
    assert all(n["class_name"]=="floor_lamp" for n in g["nodes"])
    assert substitute(g,text,[],{})==(g,text,{})
