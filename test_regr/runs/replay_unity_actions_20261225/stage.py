"""Launch a private CPU-only Unity stage on gpu2, leaving the baseline intact."""

import csv
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
code = here.parent / "domiknows/embodiedAgent/unity"
failed = {
    r["plan"]
    for r in csv.DictReader(
        (here.parent / "replay_unity_stops_20261225/stops.csv").open()
    )
    if r["after"] != "completed"
}
stage = sys.argv[1]
assert stage.startswith("vhActions") and stage.isalnum() and len(failed) == 38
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
subprocess.run(
    [
        "scp",
        "-q",
        str(code / "LiveActions.cs"),
        str(code / "ShelfView.cs"),
        str(code / "live_actions.py"),
        str(code / "coverage_audit.py"),
        str(code / "fixture_evidence.py"),
        str(code / "fixture_trials.py"),
        str(code / "reconstruction.py"),
        str(here / "setup.sh"),
        "gpu2:" + remote + "/",
    ],
    check=True,
)
run(f"set -eu\ncd {remote}\necho '{json.dumps(jobs)}' > selected.json\nbash setup.sh\n")
