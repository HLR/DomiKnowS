"""Opt-in wetted-wall contact for the stationary metered simulator fixture.

Trebor PFA/PTFE chart, 20 C column, ideal conditions. Model single aqueous
feed contact only. Does not assess reaction products or mixing hazards.
No conclusion about the stock mesh's composition follows from this model.
"""
from pathlib import Path
import argparse
import json

from domiknows.embodiedAgent.native_assets import component_key

CHART = "https://treborintl.com/chemical-resistance-chart/"
PROFILE = "modeled-pfa-feed-contact-20C-v1"
FLASK = "obj/meshes/tube/flask/flask.xml"
TUBE = "obj/meshes/tube/tube/tube.xml"

# Each entry identifies a published row, not an experiment or successful plan.
# General metallic salt classification is weaker than an individual test.
RATINGS = {
    "Hydrochloric Acid, 1-5%": "E",
    "Sulfuric Acid, 1-6%": "E",
    "Sodium Hydroxide, 1%": "E",
    "Silver Nitrate": "E",
    "Salt Solutions, Metallic": "E",
}
FEEDS = {
    "HCl": "Hydrochloric Acid, 1-5%",
    "H2SO4": "Sulfuric Acid, 1-6%",
    "NaOH": "Sodium Hydroxide, 1%",
    "AgNO3": "Silver Nitrate",
    **{s: "Salt Solutions, Metallic" for s in (
        "NaCl", "Na2CO3", "BaCl2", "K2CrO4", "Pb(NO3)2", "Ba(NO3)2")},
}


def contact(scene, instrument, *, profile):
    """Attach provenance only to covered operations in a separate fixture copy."""
    if profile != PROFILE or instrument.get("model") != "stationary metered fixture":
        raise ValueError("Unsupported modeled fixture")
    components = scene["components"]
    reset = component_key(dict(components=components, room=scene.get("scene")))
    if instrument.get("scene_sha256") != reset or instrument.get("modified") is not False:
        raise ValueError("Unmatched native reset")
    parts = {c["name"]: c for c in components}
    if len(parts) != len(components):
        raise ValueError("Ambiguous component name")
    pours = []
    for row in instrument["pours"]:
        if "material_compatible" in row or "contact" in row:
            raise ValueError("Cannot replace existing material evidence")
        source = parts[row["subject"]]
        receiver = parts[row["destination"]]
        feed = source.get("solution")
        entry = FEEDS.get(feed)
        if (row["action"] != "pour" or source["class"] != "ChemistryTube"
                or source.get("xml_path") != TUBE or feed != source["name"]
                or receiver["name"] != "flask" or receiver["class"] != "CommonContainer"
                or receiver.get("xml_path") != FLASK or receiver.get("materials")
                or RATINGS.get(entry) != "E"):
            pours.append(row)
            continue
        evidence = dict(profile=profile, scope="individual feed to modeled receiver wall",
                        material="PFA", temperature_C=20, medium="aqueous", solution=feed,
                        chart=CHART, chart_row=entry, rating=RATINGS[entry],
                        basis="class" if entry == "Salt Solutions, Metallic" else "individual",
                        reading_sha256=component_key([reset, row]))
        pours.append(dict(row, contact=evidence, material_compatible=True,
                          source=f"{row['source']} + {profile}, {CHART} {entry}"))
    return dict(instrument, pours=pours, receiver_contact_profile=profile)


def validate_contact(scene, instrument):
    """Rebuild the modeled evidence and verify the binding to the capture."""
    profile = instrument["receiver_contact_profile"]
    original = []
    for row in instrument["pours"]:
        base = dict(row)
        if "contact" in base:
            del base["contact"]
            base.pop("material_compatible", None)
            base["source"] = base["source"].split(f" + {profile},", 1)[0]
        original.append(base)
    rebuilt = contact(scene, dict(instrument, pours=original), profile=profile)
    if component_key(rebuilt) != component_key(instrument):
        raise ValueError("Invalid receiver contact evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", required=True, choices=[PROFILE])
    args = parser.parse_args()
    original = args.capture / "instruments.json"
    if args.output.resolve() == original.resolve():
        parser.error("Use a separate modeled output")
    data = json.loads(original.read_text(encoding="utf8"))
    count = 0
    for key, instrument in data.items():
        if not any(p["destination"] == "flask" for p in instrument.get("pours", ())):
            continue
        path = args.capture / "replacements" / key / "env_config/env_config.json"
        scene = json.loads(path.read_text(encoding="utf8"))["task"]
        data[key] = contact(scene, instrument, profile=args.profile)
        count += sum("contact" in p for p in data[key]["pours"])
    args.output.write_text(json.dumps(data, indent=2), encoding="utf8")
    print(count, "modeled contact readings")


if __name__ == "__main__":
    main()
