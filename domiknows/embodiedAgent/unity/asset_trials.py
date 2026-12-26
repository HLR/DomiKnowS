"""Audit supplementary calibrated recordings without promoting proxy evidence."""

import gzip
import json
import re
from hashlib import sha256
from pathlib import Path

from .fixture_surfaces import surfaces
from .live_actions import verified_actions
from .metered_release import plate_meter
from .session import digest


def dose_receipt(audit, spec):
    lines = audit.splitlines()
    if not spec or not verified_actions([spec], lines):
        return False
    if lines.count("live-start\t" + spec) != 1:
        return False
    start = lines.index("live-start\t" + spec)
    end = next(
        i for i, s in enumerate(lines) if s.startswith("live-end\t" + spec + "\t")
    )
    fields = lines[end].split("\t")
    # Unity meters ten half-unit parcels plus a dry alignment test.
    # ActionDriver checks flow_stopped at upright, then mass_balanced at wait.
    if len(fields) != 18 or fields[2:4] != ["wait", "complete"]:
        return False
    step = spec.split()[0]
    motions = [s for s in lines[start:end] if s.startswith("live-motion\t")]
    if motions != [f"live-motion\t{step}\t{phase}" for phase in
                   ("aim", "tilt", "dispense", "upright", "wait")]:
        return False
    if "drive-complete\t" + "\t".join(fields[1:]) not in lines[end+1:]:
        return False
    hits = [
        s
        for s in lines[start:end]
        if s.startswith("parcel-hit\t" + spec.split()[0] + "\t")
    ]
    try:
        return (
            len(hits) == 11
            and lines.index(motions[0]) < lines.index(hits[0]) < lines.index(motions[1])
            and sum(s in hits for s in lines[lines.index(motions[1]):lines.index(motions[3])]) == 10
            and 0 <= float(fields[4]) <= 1.3
            and [float(fields[i]) for i in [5, 15, 16, 17]] == [5, 15, 0, 5]
        )
    except ValueError:
        return False


def inspect(root, mode, job, scripts):
    plan = job["key"]
    i = job["limit"] - 1
    command = scripts[plan][i]
    if job["cmd"] != command or job["label"] != f"{plan}-op{i}":
        raise ValueError("Wrong detailed operation")
    base = root / mode / job["label"]
    result = json.loads(base.with_suffix(".json").read_text())
    if (
        result["key"] != plan
        or result["status"] == "execution_error"
        or not result.get("prefix_only")
        or result.get("submitted") != i + 1
    ):
        raise ValueError("Missing or interrupted supplementary trial " + str(base))
    row = {
        "plan": plan,
        "index": i,
        "source": mode,
        "command": command,
        "status": result["status"],
        "reason": result.get("message"),
        "diagnostic_only": True,
    }
    file = base.with_suffix(".audit")
    if not file.exists():
        if result["status"] == "completed":
            raise ValueError("Missing controller audit")
        return row
    raw = file.read_bytes()
    lines = raw.decode().splitlines()
    row["audit"] = sha256(raw).hexdigest()
    repair = json.loads(base.with_suffix(".repair.json").read_text())
    with gzip.open(base.with_suffix(".graph.gz")) as stream:
        reset = json.load(stream)
    row["reset"] = digest(reset)
    n = repair["indices"][i]
    row["native"] = repair["native_commands"][n]
    if mode in ("meter", "face", "held"):
        graph = json.loads((root / "inputs" / (plan + ".json")).read_text())
        spec = plate_meter(repair["native_commands"], graph)
        row["metered"] = bool(
            spec
            and repair.get("metered_release") == spec
            and result["status"] == "completed"
            and dose_receipt(raw.decode(), spec)
        )
        row["endpoint"] = [s for s in lines if s.startswith("live-end\t")]
    elif mode == "textiles":
        row["retained_layers"] = [
            s.split("\t")[1:] for s in lines if s.startswith("textile-reset\t")
        ]
    elif mode == "detail":
        owner = int(re.findall(r"\((?:\d+\.)?(\d+)\)", command)[0])
        row["owner"] = owner
        row["meshes"] = sorted({s for s in lines if s.startswith("asset-mesh\t")})
        row["switches"] = sorted({s for s in lines if s.startswith("asset-switch\t")})
        row["missing_switch"] = any(s.startswith("missing-switch\t") for s in lines)
        if "<toilet>" in command and result["status"] == "completed":
            if row["native"] != f"[OPEN] <toilet> ({owner})":
                raise ValueError("Wrong lid")
            row["surface"] = surfaces(base, owner, (n, "OPEN"))
    return row


def build(folder):
    folder = Path(folder).resolve()
    root = folder / "batch/virtualhome"
    scripts = json.loads((folder / "scripts13.json").read_text())
    records = []
    for mode in ("detail", "meter", "textiles", "held", "face"):
        if mode in ("held", "face") and not (root / mode).is_dir():
            continue
        jobs = json.loads(
            (root / mode).resolve().parents[2].joinpath("isolates.json").read_text()
        )
        if not jobs or len({x["label"] for x in jobs}) != len(jobs):
            raise ValueError("Missing or duplicate supplemental jobs")
        for job in jobs:
            records.append(inspect(root, mode, job, scripts))
    (folder / "asset-trials.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    return records


if __name__ == "__main__":
    print(len(build(".")), "supplementary physical trials")
