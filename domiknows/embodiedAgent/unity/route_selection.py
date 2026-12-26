"""Choose a complete, matching physical rerun after avatar contact, before DFA evaluation."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

from .session import digest


def measure(folder, key, indices):
    base = Path(folder) / key
    status = json.loads(base.with_suffix(".json").read_bytes())
    if (
        status["key"] != key
        or status.get("prefix_only")
        or status["status"] != "completed"
    ):
        raise ValueError("Incomplete full replay")
    with gzip.open(base.with_suffix(".graph.gz")) as f:
        reset = digest(json.load(f))
    commands = json.loads(base.with_suffix(".repair.json").read_bytes())
    audit = base.with_suffix(".audit").read_bytes()
    lines = [line.split("\t") for line in audit.decode().splitlines()]
    result = {}
    for i in indices:
        n = commands["indices"][i]
        samples = [x for x in lines if x[0] == "skin-box" and x[1] == str(n)]
        if not samples or not any(
            x[0] == "stance-observed" and x[1] == str(n) for x in lines
        ):
            raise ValueError("Missing controller evidence")
        result[str(i)] = sum(int(x[6]) > 0 for x in samples)
    return {
        "graph": reset,
        "repair": digest(commands),
        "audit": sha256(audit).hexdigest(),
        "trace": sha256(base.with_suffix(".tsv.gz").read_bytes()).hexdigest(),
        "contact_samples": result,
    }


def choose(primary, alternatives):
    if not any(primary["contact_samples"].values()):
        return None
    for i, rec in enumerate(alternatives):
        if (
            rec["graph"] == primary["graph"]
            and rec["repair"] == primary["repair"]
            and rec["contact_samples"].keys() == primary["contact_samples"].keys()
            and rec["trace"] != primary["trace"]
            and rec["audit"] != primary["audit"]
            and not any(rec["contact_samples"].values())
        ):
            return i
    return None


def stage(original, alternatives, dest, key, indices):
    """Create a new stage. Preserve every failed recording and never splice operations."""
    primary = measure(original, key, indices)
    records = [measure(folder, key, indices) for folder in alternatives]
    index = choose(primary, records)
    if index is None:
        raise ValueError("No matching complete route")
    new = alternatives[index]
    dest.mkdir()
    for path in original.iterdir():
        if not path.name.startswith(key + "."):
            (dest / path.name).symlink_to(path.resolve())
    for path in new.glob(key + ".*"):
        (dest / path.name).symlink_to(path.resolve())
    report = {"original": primary, "alternatives": records, "chosen": index, "key": key}
    (dest.parent / "route-selection.json").write_text(json.dumps(report, indent=2))
    return report
