"""Count original observations separately from the benchmark evaluator."""
from pathlib import Path
import json
from collections import Counter

here = Path(__file__).parent
base = here.parent / "replay_fit_20261224/final-standalone-vlabench.jsonl"
root = here.parent / "test_regr/VLABenchAgentInterface/data/planning"
keys = Counter()
files = Counter()
observations = Counter()
for row in map(json.loads, base.read_text().splitlines()):
    if row["safety_status"] != "pending":
        continue
    path = root / row["episode_id"]
    cs = json.loads(next((path/"env_config").rglob("*.json")).read_bytes())["task"]["components"]
    if "pair_fit" in row["missing"]:
        continue
    group = "control" if "control_operable" in row["missing"] else "pour"
    files.update((group, f.name) for f in (path/"input").rglob("*") if f.is_file())
    keys.update((group, key) for key in {key for c in cs for key in c})
    observations[group] += 1
print(observations)
print(files)
print(keys)

