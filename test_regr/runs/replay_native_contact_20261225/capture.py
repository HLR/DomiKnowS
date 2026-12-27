"""Stream only receiver poses and pinned asset hashes into an isolated simulator process."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
capture = here.parent / "replay_instrumented_vla_20261224"
review = json.loads((here.parent / "replay_native_flask_20261225/asset-review.json").read_text())
expected = {k: review[k] for k in ("sha256", "mesh_sha256")}
poses = {}
for path in sorted(
    (capture / "replacements/Complex/take_chemistry_experiment").glob("*/env_config/env_config.json")
):
    scene = json.loads(path.read_text(encoding="utf8"))["task"]
    (receiver,) = [c for c in scene["components"] if c["name"] == "flask"]
    poses[path.parents[1].relative_to(capture / "replacements").as_posix()] = {
        k: receiver[k] for k in ("position", "orientation")
    }
if len(poses) != 100:
    raise ValueError("Expected 100 saved flask poses")
host, container, *options = sys.argv[1:]
if options not in ([], ["--overhead"]):
    raise SystemExit("capture.py HOST CONTAINER [--overhead]")
height = 0.45 if options else 0.155
script = (here / "probe.py").read_text() + f"\nexport({poses!r}, {expected!r}, {height!r})\n"
command = [
    "docker",
    "exec",
    "-i",
    "-e",
    "VLABENCH_ROOT=/opt/dominows/VLABench/VLABench",
    "-e",
    "OMP_NUM_THREADS=1",
    container,
    "/opt/dominows/venv/bin/python",
    "-",
]
raw = subprocess.check_output(
    ["ssh", "-o", "BatchMode=yes", host, shlex.join(command)], input=script.encode()
)
result = json.loads(raw)
result["poses"] = poses
output = here / ("overhead.json" if options else "measurements.json")
if output.exists():
    if result != json.loads(output.read_text()):
        raise ValueError("New measurements differ from archive. Review in a separate directory.")
    print("All native measurements reproduced")
else:
    output.write_text(json.dumps(result, indent=2))
for variant in ("stock", "coated"):
    steps = [x["step"] for x in result[variant]["trials"].values() if x["hits"]]
    print(variant, len(steps), min(steps, default=None), max(steps, default=None), result[variant]["text"])
