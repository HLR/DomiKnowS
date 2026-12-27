"""Launch a private CPU-only Unity stage on gpu2, leaving the baseline intact."""

import csv
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
code = here.parent / "domiknows/embodiedAgent/unity"
failed = {
    r["plan"]
    for r in csv.DictReader(
        (here.parent / "replay_unity_selection_20261226/actions.csv").open()
    )
    if r["after"] != "completed"
}
stage = sys.argv[1]
assert stage.startswith("vhInteract") and stage.isalnum() and len(failed) == 18
jobs = sys.argv[2:] or sorted(failed)
assert set(jobs) <= failed
remote = "experiments/eai_igibson_replay/" + stage


def run(command):
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "gpu2", "bash -s"],
        input=command.encode(),
        check=True,
    )


run(f"set -eu\nmkdir {remote}\n")
with tempfile.TemporaryDirectory() as temp:
    archive = Path(temp) / "stage.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for pattern in ("*.cs", "*.py", "*.sh"):
            for path in code.glob(pattern):
                z.writestr(path.name, path.read_bytes().replace(b"\r\n", b"\n"))
        z.write(here / "run_native.sh", "run_native.sh")
        z.writestr("requested.json", json.dumps(jobs))
    subprocess.run(["scp", "-q", str(archive), "gpu2:" + remote + "/"], check=True)
run(f"set -eu\ncd {remote}\npython3 -m zipfile -e stage.zip .\nbash run_native.sh\n")
