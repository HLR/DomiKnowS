"""Identify the observation keys needed by replay. This report is never loaded as evidence."""
from pathlib import Path
import csv
import json
import hashlib
from collections import Counter

here = Path(__file__).parent
before = here.parent / "replay_fit_20261224"
root = here.parent / "test_regr/VLABenchAgentInterface/data/planning"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


count = Counter()
with (here/"measurement-gaps.csv").open("w", newline="", encoding="utf8") as out:
    writer = csv.writer(out)
    writer.writerow(["episode_id","scene_sha256","operation","prefix_sha256","action","subject","destination","required"])
    for row in map(json.loads,(before/"final-standalone-vlabench.jsonl").read_text().splitlines()):
        if "receiver_has_room" not in row["missing"] and "control_matches_fixture" not in row["missing"]:
            continue
        episode = row["episode_id"]
        path = root / episode
        task = json.loads(next((path/"env_config").rglob("*.json")).read_bytes())["task"]
        cs = task["components"]
        key = digest(dict(components=cs,room=task.get("scene")))
        if "control_matches_fixture" in row["missing"]:
            buttons = [c["name"] for c in cs if c["class"]=="Button"]
            writer.writerow([episode,key,0,digest([]),"press"," ".join(buttons),"","reflectance by button"])
            count["panels"] += 1
            continue
        reference = json.loads(next((path/"output").glob("*.json")).read_bytes())
        plan = reference.get("skill_sequence",reference.get("operation_sequence"))
        held = None
        for index,step in enumerate(plan):
            if step["name"]=="pick":
                held = cs[step["params"]["target_entity_name"]]["name"]
            elif step["name"]=="place":
                held = None
            elif step["name"]=="pour":
                assert held
                target = cs[step["params"]["target_container_name"]]["name"]
                required = "dose_ml fill_before_ml capacity_ml stream_path"
                if "material_compatible" in row["missing"]:
                    required += " material_compatible"
                writer.writerow([episode,key,index,digest(plan[:index]),"pour",held,target,required])
                count["pours"] += 1
print(count)

