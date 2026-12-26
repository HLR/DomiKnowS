"""Retry an obstructed sink grasp with a separate controller recording."""

import gzip
import json
from hashlib import sha256

from . import scan
from .calibrated_fixtures import evaluate, identities, valid
from .checkpoints import grasp, snapshot
from .payload_trials import trial
from .session import digest


def bound(row, proof):
    i = row["index"]
    if (
        row["source"] != "checkpoint"
        or identities(row)[1] != "sink"
        or row["action"] != "putback"
        or proof.get("audit") != row.get("audit")
        or proof.get("trace") != row.get("trace")
        or proof.get("original") == row.get("trace")
        or len(proof.get("original", "")) != 64
        or proof.get("prefix") != row["prefix"]
        or proof.get("index") != i
        or len(row["events"]) != i
    ):
        return False
    try:
        g = grasp(row)
    except ValueError:
        return False
    return (
        proof.get("grab") == g
        and proof.get("subject") == row["subject"]
        and row["events"][g] == ["grab", [row["subject"]]]
        and 0 < proof.get("approaches", 0) <= 6
    )


def same_prefix(original, alternate, i):
    """Allow a native prefix to include the blocked release after the shared grasp."""
    commands = original.get("native_commands", [])
    indices = original.get("indices", [])
    return (
        not original.get("drives")
        and len(commands) in (i, i + 1)
        and indices == list(range(len(commands)))
        and alternate.get("indices") == list(range(i))
        and alternate.get("native_commands") == commands[:i]
        and (len(commands) == i or commands[i].startswith("[PUTBACK] "))
    )


def retry(client, root, scene, row, repair, retained, windows):
    if (
        identities(row)[1] != "sink"
        or row.get("recovery")
        or (row.get("measurement") or {}).get("blocker") != "obstructed grasp"
    ):
        return None
    i = row["index"]
    for folder in ("basin", *("basin" + str(j) for j in range(1, 10))):
        base = root / folder / (row["plan"] + "-op" + str(i))
        result = try_approach(client, base, scene, row, repair, retained, windows)
        if result is not None:
            return result
    return None


def try_approach(client, base, scene, row, repair, retained, windows):
    """Retest each separately recorded route against this scene and retained loads."""
    i = row["index"]
    if not base.with_suffix(".json").is_file():
        return None
    result = json.loads(base.with_suffix(".json").read_text())
    if (
        result.get("status") != "completed"
        or result.get("key") != row["plan"]
        or result.get("prefix_only") is not True
        or result.get("submitted") != i
    ):
        return None
    alt = json.loads(base.with_suffix(".repair.json").read_text())
    if (
        not alt.get("geometry_search")
        or alt.get("drives")
        or not same_prefix(repair, alt, i)
        or any(
            alt.get(k) != repair.get(k)
            for k in (
                "layout",
                "mounts",
                "slot_requests",
                "removed",
                "insertions",
            )
        )
    ):
        return None
    with gzip.open(base.with_suffix(".graph.gz")) as stream:
        if digest(json.load(stream)) != row["reset"]:
            return None
    raw = base.with_suffix(".audit").read_bytes()
    lines = raw.decode().splitlines()
    g = grasp(row)
    token = str(g) + "\t" + row["subject"].rsplit("_", 1)[1] + "\t"
    counts = [
        int(x.split("\t")[-1])
        for x in lines
        if x.startswith("basin-approach\tSink\t") and x.split("\t")[-1].isdigit()
    ]
    if not counts or sum(x.startswith("reach-result\t" + token) for x in lines) != 1:
        return None
    path = base.with_suffix(".tsv.gz")
    data = scan.load(path)
    if not data:
        return None
    proposal = dict(
        row,
        source="checkpoint",
        trace=sha256(path.read_bytes()).hexdigest(),
        audit=sha256(raw).hexdigest(),
    )
    proposal["checkpoint"] = snapshot(proposal, alt, result, windows(base), data)
    proposal["recovery"] = {
        "method": "basin-reach",
        "recording": base.parent.name,
        "original": row["trace"],
        "trace": proposal["trace"],
        "audit": proposal["audit"],
        "prefix": row["prefix"],
        "index": i,
        "grab": g,
        "subject": row["subject"],
        "approaches": max(counts),
    }
    proposal["measurement"] = trial(
        client, data, None, proposal, identities(row), retained
    )
    if proposal["measurement"] and valid(proposal, scene) and evaluate(proposal):
        row.update(proposal)
        return path
    return None
