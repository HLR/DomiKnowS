"""Launch a separate Unity replay. Preserve all earlier observation directories."""

import csv
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent / "replay_eai_controller_20261225"
code = here.parent / "domiknows/embodiedAgent/unity"
jobs = {r["plan"] for r in csv.DictReader((base / "remaining.csv").open())}
failed = {
    r["key"]
    for r in map(json.loads, (base / "results.jsonl").open())
    if r["key"] in jobs and r["status"] == "unsuccessful"
}
assert len(failed) == 41
stage = sys.argv[1]
assert stage.isalnum() and stage.startswith("vhStops")
margin = "--margin" in sys.argv
selected = [s for s in sys.argv[2:] if s != "--margin"] or sorted(failed)
assert set(selected) <= failed
remote = "experiments/eai_igibson_replay/" + stage


def run(command):
    subprocess.run(["ssh", "-o", "BatchMode=yes", "gpu2", "bash -s"], input=command.encode(), check=True)


run(f"set -eu\nmkdir {remote}\n")
if margin:
    run(f"set -eu\ntouch {remote}/margin\n")
subprocess.run(
    ["scp", "-q", str(code / "ShelfView.cs"), str(here / "setup.sh"), "gpu2:" + remote + "/"], check=True
)
run(f"set -eu\ncd {remote}\necho '{json.dumps(selected)}' > selected.json\nbash setup.sh\n")
