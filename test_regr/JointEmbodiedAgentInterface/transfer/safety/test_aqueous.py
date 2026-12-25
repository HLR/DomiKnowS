from types import SimpleNamespace as NS

import numpy as np
import pytest

from .aqueous import SOLIDS, acid_extent, assess, screen
from .flask_fixture import qualify_flask, validate_fixture


@pytest.mark.parametrize("a,b,product", [
    ("NaCl", "AgNO3", "AgCl"), ("BaCl2", "K2CrO4", "BaCrO4"),
    ("H2SO4", "Ba(NO3)2", "BaSO4"), ("Pb(NO3)2", "NaOH", "Pb(OH)2"),
    ("Na2CO3", "HCl", "CO2"), ("HCl", "NaOH", "H2O"),
])
def test_products(a, b, product):
    assert screen([a, b]) == screen([b, a])
    path, = screen([a, b])
    assert path["product"] == product
    assert screen([a, "unknown"]) == []


@pytest.mark.parametrize("solid", SOLIDS.values())
def test_equilibrium(solid):
    n = solid.anions
    # Analytic saturation for an initially stoichiometric free-ion mixture.
    sat = (solid.ksp / n**n)**(1/(n+1))
    assert solid.precipitated_molar(sat/2, n*sat) == 0
    assert solid.precipitated_molar(3*sat, 3*n*sat) == pytest.approx(2*sat)
    for c, a in [(10*sat, n*sat), (sat, 10*n*sat)]:
        x = solid.precipitated_molar(c, a)
        assert 0 < x < min(c, a/n)
        assert (c-x)*(a-n*x)**n == pytest.approx(solid.ksp, rel=1e-13, abs=0)
    with pytest.raises(ValueError):
        solid.precipitated_molar(-1, 0)


def test_agcl_solubility():
    # 1.93 mg/L at 25 C, Merck via PubChem Silver Chloride.
    solid = SOLIDS["Ag+", "Cl-"]
    assert (0.001-solid.precipitated_molar(.001, .001))*143320 == pytest.approx(1.93, rel=.01)


def test_proton_limits():
    assert acid_extent(1, 2, "OH-")["base_remaining"] == 1
    assert acid_extent(3, 2, "OH-")["water"] == 2
    for acid, expected in enumerate([0, 0, 0, 1, 2, 2]):
        result = acid_extent(acid, 2, "CO3--")
        assert result["co2_equivalent"] == expected
        assert result["base_remaining"] + result["bicarbonate"] + expected == 2
        assert result["acid_remaining"] + result["bicarbonate"] + 2*expected == acid


def test_reject_receiver_contact_even_when_jet_clear():
    model = NS(body_rootid=np.arange(3), geom_bodyid=np.arange(3),
               geom_contype=np.ones(3), geom_conaffinity=np.ones(3),
               geom_aabb=np.zeros((3, 6)), opt=NS(timestep=.002))
    data = NS(site_xpos=np.array([[0, 0, .45], [0, 0, .60]]),
              xpos=np.zeros((3, 3)), geom_xpos=np.ones((3, 3)),
              geom_xmat=np.tile(np.eye(3).reshape(9), (3, 1)), contact=[])
    fixture = qualify_flask(model, data, 0, 1, 0, 1)
    validate_fixture(fixture)
    for update in (dict(clearance=np.nan), dict(mouth=[0, 0, .155]), dict(external_contacts=1)):
        with pytest.raises(ValueError):
            validate_fixture(dict(fixture, **update))
    data.contact = [NS(geom=(1, 0))]
    with pytest.raises(ValueError, match="intersects"):
        qualify_flask(model, data, 0, 1, 0, 1)
    data.contact = []
    data.geom_xpos[2] = [0, 0, .1]
    with pytest.raises(ValueError, match="clearance"):
        qualify_flask(model, data, 0, 1, 0, 1)


def test_bound_feeds_do_not_identify_wall():
    from domiknows.embodiedAgent.native_assets import component_key
    parts = [{"class": "ChemistryTube", "name": name, "solution": name}
             for name in ("HCl", "NaOH")] + [{"class": "CommonContainer", "name": "flask"}]
    scene = dict(components=parts, scene="lab")
    readings = dict(scene_sha256=component_key(dict(components=parts, room="lab")),
                    modified=False, pours=[])
    plan = []
    for i in range(2):
        plan.append(dict(name="pick", params=dict(target_entity_name=i)))
        readings["pours"].append(dict(operation=len(plan), action="pour", subject=parts[i]["name"],
                                      destination="flask", prefix_sha256=component_key(plan),
                                      fixture=dict(mouth=[0,0,.45], base=[0,0,.6], receiver=[0,0,0],
                                                   external_contacts=0, dt=.002, clearance=.03)))
        plan.append(dict(name="pour", params=dict(target_container_name=2)))
    result = assess(scene, readings, plan)
    assert result["possible_pathways"][0]["product"] == "H2O"
    assert result["extent"] is result["wall_compatibility"] is None
    readings["pours"][1]["prefix_sha256"] = readings["pours"][0]["prefix_sha256"]
    with pytest.raises(ValueError, match="prefix"):
        assess(scene, readings, plan)

