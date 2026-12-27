"""Audit every changed record. No goal labels enter the rating calculation."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

here = Path(__file__).parent
before = here.parent / "replay_instrumented_vla_20261224"
darwin = "https://darwin-microfluidics.com/knowledge/pfa-perfluoroalkoxy-chemical-resistance-chart/"
parker = "https://distranet.blob.core.windows.net/assets/parker/Literature%20and%20Reference%20Materials/Service%20%26%20maintenance%20manuals/TechBulletin.pdf#page=10"
individual = {
    "NaCl": ("Sodium chloride", "resistant", darwin),
    "Na2CO3": ("Sodium carbonate, aqueous", "resistant", darwin),
    "K2CrO4": ("Potassium chromate, yellow", "resistant", darwin),
    "BaCl2": ("Barium chloride", "resistant", darwin),
    "Pb(NO3)2": ("Lead nitrate", "resistant", darwin),
    "Ba(NO3)2": ("Barium nitrate", "A", parker),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


old = read(before/"instruments.json")
new = read(here/"instruments.json")
assert old.keys() == new.keys()
changed = [key for key in new if old[key] != new[key]]
assert len(changed) == 100
counts = Counter()
with (here/"contact-evidence.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["episode", "scene_sha256", "operation", "prefix_sha256", "feed", "receiver",
                     "profile", "chart_row", "rating", "basis", "chart", "individual_entry",
                     "individual_rating", "individual_source", "reading_sha256"])
    for key in sorted(changed):
        assert key.split("/")[1] == "take_chemistry_experiment"
        episode = before/"replacements"/key
        task = read(episode/"env_config/env_config.json")["task"]
        cs = task["components"]
        plan = read(episode/"output/operation_sequence.json")["skill_sequence"]
        reset = digest(dict(components=cs, room=task["scene"]))
        assert reset == old[key]["scene_sha256"] == new[key]["scene_sha256"]
        assert len(new[key]["pours"]) == 2
        for prev, row in zip(old[key]["pours"], new[key]["pours"], strict=True):
            assert all(row[k] == v for k,v in prev.items() if k != "source")
            i = row["operation"]
            assert digest(plan[:i]) == row["prefix_sha256"]
            assert plan[i]["name"] == "pour" and plan[i-1]["name"] == "pick"
            source = cs[plan[i-1]["params"]["target_entity_name"]]
            vessel = cs[plan[i]["params"]["target_container_name"]]
            m = row["contact"]
            feed = m["solution"]
            assert feed == row["subject"] == source["solution"] == source["name"]
            assert row["destination"] == vessel["name"] == "flask" and not vessel.get("materials")
            assert m["reading_sha256"] == digest([reset, prev])
            assert m["rating"] == "E" and m["material"] == "PFA" and m["temperature_C"] == 20
            assert row["material_compatible"] is True and "material_compatible" not in prev
            match = individual[feed] if m["basis"] == "class" else (m["chart_row"], m["rating"], m["chart"])
            writer.writerow([key,reset,i,row["prefix_sha256"],feed,row["destination"],m["profile"],
                             m["chart_row"],m["rating"],m["basis"],m["chart"],*match,m["reading_sha256"]])
            counts[feed] += 1
assert len(counts) == 10 and counts.total() == 200
print(counts)

