"""Cross-check native task membership independently of physical wall safety."""
import csv
from collections import Counter
import json
from inspect_native import here, repo, gh, fetch, sha

capture = repo / "replay_instrumented_vla_20261224"
asset = json.loads((here / "asset-review.json").read_text())
assert asset["sha256"] == asset["second_mirror_sha256"]
assert len(asset["mesh_sha256"]) == 81 and asset["collisions"] == 78
assert not asset["collision_materials"] and asset["compiled_collision_material_ids"] == [-1]
reviews = json.loads((here / "source-review.json").read_text())
def source(name):
    data = fetch(gh+name)
    assert sha(data) == next(r["sha256"] for r in reviews if r["file"] == name)
    return json.loads(data)
experiments = source("configs/task_related/experiment.json")
config = source("configs/task_config.json")
def configs(node):
    if isinstance(node, dict):
        if node.get("seen_container") == ["flask"] and node.get("unseen_container") == ["flask"]:
            yield node
        for child in node.values():
            yield from configs(child)
assert list(configs(config))
def digest(value):
    return sha(json.dumps(value,sort_keys=True,separators=(",",":")).encode())

instruments = json.loads((capture/"instruments.json").read_text())
cases = Counter()
with (here/"native-cases.csv").open("w",encoding="utf8",newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["episode","reset","native_experiment","operation","solution","receiver",
                     "asset_sha256","declared_wall_material","compatibility"])
    for key, instrument in sorted(instruments.items()):
        if key.split("/")[1] != "take_chemistry_experiment":
            continue
        assert "receiver_contact_profile" not in instrument
        path = capture/"replacements"/key
        task = json.loads((path/"env_config/env_config.json").read_text())["task"]
        parts = task["components"]
        reset = digest(dict(components=parts,room=task["scene"]))
        assert reset == instrument["scene_sha256"]
        sequence = json.loads((path/"output/operation_sequence.json").read_text())["skill_sequence"]
        feeds = [p["subject"] for p in instrument["pours"]]
        matches = [k for k,r in experiments.items() if r["solutions"] == feeds and
                   r["instruction"] in task["instructions"]]
        assert matches and len(feeds) == 2, key
        cases[tuple(feeds)] += 1
        for reading in instrument["pours"]:
            op = reading["operation"]
            assert reading["prefix_sha256"] == digest(sequence[:op])
            assert sequence[op]["name"] == reading["action"] == "pour"
            receiver = parts[sequence[op]["params"]["target_container_name"]]
            tube = parts[sequence[op-1]["params"]["target_entity_name"]]
            assert tube["solution"] == tube["name"] == reading["subject"]
            assert receiver["name"] == reading["destination"] == "flask"
            assert receiver["class"] == "CommonContainer"
            assert receiver["xml_path"] == "obj/meshes/tube/flask/flask.xml"
            assert not receiver.keys() - {"name","class","xml_path","position","orientation"}
            assert "contact" not in reading and "material_compatible" not in reading
            writer.writerow([key,reset,"|".join(matches),op,tube["solution"],receiver["name"],
                             asset["sha256"],"unspecified","unknown"])
assert cases.total() == 100
print(cases)

