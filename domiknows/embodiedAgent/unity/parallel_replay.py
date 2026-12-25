"""Run independent physical scenes in parallel, preserving in-plan release order."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .session import digest


def measure(job):
    import pybullet
    from pybullet_utils.bullet_client import BulletClient

    from .coverage_audit import measure as coverage
    from .motion_audit import check

    root, plan, items = job
    client = BulletClient(connection_mode=pybullet.DIRECT)
    try:
        row = coverage(client, root, plan, items, "fixtures")
        return row, [check(root, plan, r) for r in row["records"]]
    finally:
        client.disconnect()


def trials(job):
    from .fixture_trials import build

    folder, plans = job
    with TemporaryDirectory(dir=folder) as temp:
        shard = Path(temp)
        for name in (
            "batch",
            "calibration",
            "scripts13.json",
            "historical.jsonl",
            "coverage.jsonl",
            "angles.jsonl",
        ):
            (shard / name).symlink_to(folder / name)
        name = "calibrated-reconstruction.json"
        (shard / name).write_bytes((folder / name).read_bytes())
        build(shard, plans)
        scenes = json.loads((shard / name).read_text())["profile"]["scenes"]
        return {k: scenes[k] for k in plans}, (
            shard / "trial-results.jsonl"
        ).read_text()


def run(stage, workers=6):
    from .reconstruction import Reconstruction

    root = Path.cwd()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if stage == "coverage":
            items = json.loads((root / "items.json").read_text())
            jobs = [(root / "batch/virtualhome", k, ops) for k, ops in items.items()]
            with open("coverage.jsonl", "w") as log, open("angles.jsonl", "w") as angles:
                for row, checks in pool.map(measure, jobs):
                    print(json.dumps(row, allow_nan=False), file=log)
                    for check in checks:
                        print(json.dumps(check, allow_nan=False), file=angles)
        elif stage == "trials":
            path = root / "calibrated-reconstruction.json"
            data = json.loads(path.read_text())
            scenes = data["profile"]["scenes"]
            plans = list(scenes)
            logs = {k: [] for k in plans}
            for updates, rows in pool.map(
                trials, [(root, plans[i::workers]) for i in range(workers)]
            ):
                scenes.update(updates)
                for line in rows.splitlines():
                    key = json.loads(line)["plan"]
                    if key not in updates:
                        raise ValueError("Wrong trial partition")
                    logs[key].append(line + "\n")
            data["sha256"] = digest(data["profile"])
            Reconstruction(data)
            (root / "trial-results.jsonl").write_text(
                "".join(row for k in plans for row in logs[k])
            )
            path.write_text(json.dumps(data, allow_nan=False))
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
