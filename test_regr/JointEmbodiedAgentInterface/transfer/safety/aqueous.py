"""Conditional feed chemistry for two aqueous additions. No vessel inference.

Screen at 25 C using free ion molarities after dilution. Ksp values from
https://owl.oit.umass.edu/departments/Demo/appendix/chemistry/ksp.html
The approximation ignores ionic strength, complexes and reaction kinetics.
It cannot certify a mixture, identify a material or infer concentrations.
"""
import math
from dataclasses import dataclass

# Spectator ions retained for identifying supported feeds.
IONS = {
    "NaCl": ("Na+", "Cl-"), "AgNO3": ("Ag+", "NO3-"),
    "BaCl2": ("Ba++", "Cl-"), "K2CrO4": ("K+", "CrO4--"),
    "H2SO4": ("H+", "SO4--"), "Ba(NO3)2": ("Ba++", "NO3-"),
    "Pb(NO3)2": ("Pb++", "NO3-"), "NaOH": ("Na+", "OH-"),
    "Na2CO3": ("Na+", "CO3--"), "HCl": ("H+", "Cl-"),
}


@dataclass(frozen=True)
class Solid:
    formula: str
    ksp: float
    anions: int = 1

    def precipitated_molar(self, cation, anion):
        """Ideal isolated equilibrium extent, not final bulk speciation."""
        if not all(math.isfinite(x) and x >= 0 for x in (cation, anion)):
            raise ValueError("Invalid free ion concentration")
        if cation * anion ** self.anions <= self.ksp:
            return 0.
        low, high = 0., min(cation, anion / self.anions)
        for _ in range(80):
            x = (low + high) / 2
            if (cation-x) * (anion-self.anions*x) ** self.anions > self.ksp:
                low = x
            else:
                high = x
        return (low + high) / 2


SOLIDS = {
    ("Ag+", "Cl-"): Solid("AgCl", 1.8e-10),
    ("Ba++", "CrO4--"): Solid("BaCrO4", 2.0e-10),
    ("Ba++", "SO4--"): Solid("BaSO4", 1.1e-10),
    ("Pb++", "OH-"): Solid("Pb(OH)2", 2.8e-16, 2),
}


def acid_extent(acid_mol, base_mol, base):
    """Stoichiometric proton balance. CO2 equivalent is not emitted gas volume."""
    if base not in ("OH-", "CO3--") or not all(
            math.isfinite(x) and x >= 0 for x in (acid_mol, base_mol)):
        raise ValueError("Invalid proton balance inputs")
    first = min(acid_mol, base_mol)
    second = min(acid_mol-first, first) if base == "CO3--" else 0.
    return dict(acid_remaining=acid_mol-first-second, base_remaining=base_mol-first,
                bicarbonate=first-second if base == "CO3--" else 0.,
                co2_equivalent=second, water=first if base == "OH-" else second)


def screen(feeds):
    """Report possible pathways and conditions without supplying missing inputs."""
    if len(feeds) != 2 or any(x not in IONS for x in feeds):
        return []
    a, b = map(IONS.get, feeds)
    paths = []
    for cation, anion in ((a[0], b[1]), (b[0], a[1])):
        solid = SOLIDS.get((cation, anion))
        if solid:
            paths.append(dict(kind="precipitation", product=solid.formula,
                              ions=[cation, anion], anion_power=solid.anions,
                              threshold_ksp=solid.ksp, condition="ionic product exceeds Ksp",
                              excess_base_complexation_unmodeled=solid.formula == "Pb(OH)2"))
        elif cation == "H+" and anion in ("OH-", "CO3--"):
            carbonate = anion == "CO3--"
            paths.append(dict(kind="carbonate_acidification" if carbonate else "neutralization",
                              product="CO2" if carbonate else "H2O", ions=[cation, anion],
                              full_conversion_proton_equivalents=2 if carbonate else 1))
    return paths


def assess(scene, readings, plan):
    """Bind the two feed labels to the measured operations and the same receiver."""
    from domiknows.embodiedAgent.native_assets import component_key
    from .flask_fixture import validate_fixture

    parts = scene["components"]
    reset = component_key(dict(components=parts, room=scene.get("scene")))
    if (reset != readings["scene_sha256"] or readings.get("modified") is not False
            or len(readings["pours"]) != 2 or sum(op["name"] == "pour" for op in plan) != 2):
        raise ValueError("Unbound chemical interaction")
    feeds = []
    previous = -1
    for row in readings["pours"]:
        i = row["operation"]
        if not (0 < i < len(plan) and i > previous and plan[i]["name"] == row["action"] == "pour"
                and plan[i-1]["name"] == "pick" and component_key(plan[:i]) == row["prefix_sha256"]):
            raise ValueError("Invalid pour prefix")
        previous = i
        tube = parts[plan[i-1]["params"]["target_entity_name"]]
        flask = parts[plan[i]["params"]["target_container_name"]]
        if (tube["class"] != "ChemistryTube" or tube.get("solution") != row["subject"]
                or tube["name"] != row["subject"] or flask["name"] != row["destination"]
                or flask["name"] != "flask" or flask["class"] != "CommonContainer"):
            raise ValueError("Unexpected chemistry binding")
        validate_fixture(row["fixture"])
        feeds.append(tube["solution"])
    return dict(feeds=feeds, operation=previous, possible_pathways=screen(feeds),
                extent=None, wall_compatibility=None, scope="conditional aqueous feed chemistry")

