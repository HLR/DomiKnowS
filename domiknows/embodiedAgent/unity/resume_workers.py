"""Resume interrupted Unity workers. Preserve failed receipts separately."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def resume(stage, name, directory, jobs, flag, workers):
    folder = stage / "batch/virtualhome" / directory
    pending = set()
    expected = {}
    for i, job in enumerate(
        r for r in json.loads(jobs.read_text()) if r["source"] == "vh"
    ):
        key = job.get("label", job["key"])
        if not key or not all(c.isalnum() or c in "_-" for c in key):
            raise ValueError("Invalid job label")
        path = folder / (key + ".json")
        if path in expected:
            raise ValueError("Duplicate replay job")
        expected[path] = job["key"]
        if path.exists():
            row = json.loads(path.read_text())
            if (
                row["status"] != "execution_error"
                and row.get("prefix_attempt", {}).get("status") != "prefix_timeout"
            ):
                continue
        archive = stage / "interrupted" / directory
        for base in (Path("."), Path("prefix")):
            for record in (folder / base).glob(key + ".*"):
                if record.is_file():
                    target = archive / base / record.name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    if target.exists():
                        raise RuntimeError("Repeat infrastructure failure " + key)
                    record.rename(target)
        pending.add(i % workers)

    def run(i):
        with (stage / f"resume-{name}-{i}.log").open("w") as log:
            subprocess.run(
                [
                    "bash",
                    "worker.sh",
                    str(i),
                    "--v19"
                    if stage.name.startswith(("vh45", "vh46cal"))
                    else "--v18"
                    if stage.name.startswith("vh44")
                    else "--v17"
                    if stage.name.startswith("vh43")
                    else "--v16",
                    flag,
                ],
                cwd=stage,
                env=dict(os.environ, VH_REPLAY_RETRY="1"),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, sorted(pending)))
    for path, plan in expected.items():
        row = json.loads(path.read_text())
        if (
            row["key"] != plan
            or row["status"] == "execution_error"
            or row.get("prefix_attempt", {}).get("status") == "prefix_timeout"
        ):
            raise RuntimeError("Incomplete physical replay " + path.stem)


if __name__ == "__main__":
    root = Path(os.environ["R"])
    version = os.getenv("VH_STAGE_VERSION", "42")
    if version not in {"42", "43", "44", "45", "46cal"}:
        raise ValueError("Unsupported replay stage")
    stage = root / ("vh" + version)
    for name in (
        "grip",
        "checkpoint",
        "extra",
        "appliance",
        "bounded",
        "isolated",
        "full",
        "retry",
    ):
        if not (stage / (name + ".done")).exists():
            raise RuntimeError("Unfinished batch " + name)
        if name in ("grip", "checkpoint", "extra", "retry"):
            sub = root / (stage.name + name)
            resume(sub, name, "isolated30", sub / "isolates.json", "--isolated", 6)
        elif name == "full":
            resume(stage, name, "reconstructed30", root / "pending294.json", "", 12)
        else:
            jobs = {
                "isolated": "isolates",
                "bounded": "prefixjobs",
                "appliance": "appliance",
            }
            resume(
                stage, name, name + "30", stage / (jobs[name] + ".json"), "--" + name, 6
            )
