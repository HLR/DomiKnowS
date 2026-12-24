"""Audit the native model inventory for the original measurement requests."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def inspect(root, assets, requests):
    import mujoco as mj
    models = {}
    scenes = {}
    operations = Counter()
    for row in requests:
        episode = row["episode_id"]
        if episode not in scenes:
            path = next((root/episode/"env_config").rglob("*.json"))
            task = json.loads(path.read_bytes())["task"]
            scene = {"components": task["components"], "room": task.get("scene")}
            digest = hashlib.sha256(json.dumps(scene,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            if digest != row["scene_sha256"]:
                raise ValueError(f"Different reset for {episode}")
            scenes[episode] = task["components"]
        components = scenes[episode]
        operations[row["action"]] += 1
        if row["action"] == "press":
            for mirror in (c for c in components if c["class"]=="Mirrors"):
                operations["mirror_components"] += 1
                operations["explicit_mirror_map"] += int(bool(mirror.get("reflectance") and mirror.get("option_buttons")))
            continue
        for role in ("subject","destination"):
            matches = [c for c in components if c["name"]==row[role]]
            if len(matches) != 1:
                raise ValueError((episode, role))
            key = matches[0]["xml_path"]
            path = (assets/key).resolve()
            if not path.is_relative_to(assets.resolve()):
                raise ValueError(key)
            if key not in models:
                model = mj.MjModel.from_xml_path(str(path))
                models[key] = dict(xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   sensors=[model.sensor(i).name for i in range(model.nsensor)],
                                   sites=[model.site(i).name for i in range(model.nsite)],
                                   instances=Counter())
            models[key]["instances"][role] += 1
    print(json.dumps(dict(mujoco=mj.__version__, scenes=len(scenes), operations=operations, models=models),
                     sort_keys=True, indent=2))


if __name__=="__main__":
    with Path(sys.argv[3]).open(encoding="utf8") as fp:
        inspect(Path(sys.argv[1]),Path(sys.argv[2]),csv.DictReader(fp))

