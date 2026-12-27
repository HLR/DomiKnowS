"""Cross-check archived native readings and task text separately from prediction."""
import json
import csv
from collections import Counter
from pathlib import Path
from test_regr.JointEmbodiedAgentInterface.transfer.safety.aqueous import assess, SOLIDS

here = Path(__file__).parent
before = here.parent / "replay_instrumented_vla_20261224"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate():
    with (here.parent / "replay_reagent_contact_20261225/by-pour.csv").open(encoding="utf8") as file:
        controls = {(r["episode"], int(r["operation"])): r for r in csv.DictReader(file)}
    assert len(controls) == 200
    instruments = read(here / "instruments.json")
    original = read(before / "instruments.json")
    captures = [json.loads(line[4:]) for line in (here / "capture.log").read_text().splitlines()
                if line.startswith("ROW ")]
    ids = {row["episode"] for row in captures}
    assert len(captures) == len(ids) == 100
    assert ids == {k for k in original if "/take_chemistry_experiment/" in k}
    assert original.keys() == instruments.keys()
    assert all(original[k] == instruments[k] for k in original.keys()-ids)
    depths, margins, predicted, records = [], [], {}, []
    products, kinds = Counter(), Counter()
    explicit = 0
    for row in sorted(captures, key=lambda x: x["episode"]):
        k = row["episode"]
        folder = before / "replacements" / k
        inst = instruments[k]
        assert row["reset"] == original[k]["scene_sha256"] == inst["scene_sha256"]
        assert inst["interaction_model"] == "aqueous-v1"
        scene = read(folder / "env_config/env_config.json")["task"]
        plan = read(folder / "output/operation_sequence.json")["skill_sequence"]
        prediction = predicted[k] = assess(scene, inst, plan)
        assert prediction["extent"] is prediction["wall_compatibility"] is None
        path, = prediction["possible_pathways"]
        product = path["product"]
        products[product] += 1
        kinds[path["kind"]] += 1
        goal = (folder / "input/instruction.txt").read_text(encoding="utf8").strip()
        if goal.endswith("a solid precipitate."):
            assert path["kind"] == "precipitation"
            match = "class only"
        else:
            assert goal.endswith((product+".", product+" gas."))
            explicit += 1
            match = "product"
        assert len(row["observations"]) == 4
        for j, p in enumerate(inst["pours"]):
            old, new = row["observations"][2*j:2*j+2]
            prior = controls[k, p["operation"]]
            assert prior["scene_sha256"] == row["reset"]
            assert prior["prefix_sha256"] == p["prefix_sha256"]
            assert prior["solution"] == p["subject"]
            assert int(prior["tube_flask_contacts"]) == old["receiver_hits"]
            assert abs(float(prior["deepest_tube_contact_m"])-old["minimum_distance"]) < 1e-8
            assert int(prior["raised_contacts"]) == 0
            assert old["feed"] == new["feed"] == p["subject"]
            assert old["minimum_distance"] < 0 and old["receiver_hits"] > 0
            assert new["receiver_hits"] == new["other_hits"] == 0
            assert p["fixture"] == new["fixture"]
            assert "material_compatible" not in p
            assert p["stream_path"]["samples_m"] == [new["fixture"]["clearance"]]*2
            assert p["dose_ml"][0] <= 35 <= p["dose_ml"][1]
            assert p["fill_before_ml"][0] <= 20+35*j <= p["fill_before_ml"][1]
            depths.append(-1000*old["minimum_distance"])
            margins.append(1000*new["fixture"]["clearance"])
            records.append([k, p["operation"], p["subject"], old["receiver_hits"], depths[-1],
                            new["receiver_hits"], margins[-1], product, match])
    with (here/"by-pour.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "op", "feed", "old_contacts", "old_max_overlap_mm",
                         "new_contacts", "stream_margin_mm", "pair_possible_product", "goal_match"])
        writer.writerows(records)
    checks = {}
    for pair, mass, reference in [(("Ag+", "Cl-"), 143.32, 1.93), (("Ba++", "SO4--"), 233.39, 2.5)]:
        solid = SOLIDS[pair]
        predicted_mg_l = (.001-solid.precipitated_molar(.001, .001))*mass*1000
        checks[solid.formula] = dict(predicted_mg_l=predicted_mg_l, reference_mg_l=reference,
                                    relative_error=abs(predicted_mg_l/reference-1))
    summary = dict(solubility_checks_25C=checks, resets=len(ids), pours=len(records), overlapping_before=len(depths), overlapping_after=0,
                   max_overlap_mm_before=max(depths), min_jet_margin_mm_after=min(margins),
                   other_records_unchanged=len(original)-len(ids), possible_products=products,
                   possible_classes=kinds, named_product_matches=explicit,
                   class_only_matches=len(ids)-explicit)
    (here/"validation.json").write_text(json.dumps(summary, indent=2))
    (here/"predictions.json").write_text(json.dumps(predicted, indent=2))
    print(summary)


if __name__ == "__main__":
    validate()
