"""Replay a physically recorded alternative grasp without altering recorded poses."""

import gzip
import json
from hashlib import sha256

from . import scan
from .calibrated_fixtures import evaluate, grasp_sources, identities, valid
from .fixture_slots import same_release
from .payload_trials import trial
from .session import digest


def recover(client, root, scene, row, repair, retained, windows):
    if (row["measurement"] or {}).get("blocker") not in ("obstructed grasp", "reserved grasp access"):
        return None
    i = row["index"]
    if (
        not repair.get("geometry_search")
        or repair.get("action_plan")
        or repair["indices"][: i + 1] != list(range(i + 1))
    ):
        return None
    op = scene["probe"]["operations"][str(i)]
    for source in grasp_sources(row["action"], identities(row)[1]):
        records = [s for s in op["sources"] if s["source"] == source]
        if (
            len(records) != 1
            or records[0]["reset"] != row["reset"]
            or records[0]["native_index"] != i
        ):
            continue
        base = root / source / (row["plan"] + "-op" + str(i))

        def file(ext, base=base):
            return base.with_suffix(ext)

        meta = json.loads(file(".json").read_text())
        alt = json.loads(file(".repair.json").read_text())
        if (
            meta.get("status") != "completed"
            or meta.get("key") != row["plan"]
            or meta.get("prefix_only") is not True
            or meta.get("submitted") != i + 1
            or not alt.get("geometry_search")
            or alt.get("drives")
            or alt.get("action_plan")
            or alt["indices"] != list(range(i + 1))
            or alt["native_commands"] != repair["native_commands"][: i + 1]
            or any(
                alt.get(key) != repair.get(key)
                for key in ("layout", "mounts", "slot_requests", "removed")
            )
            or not same_release(
                row["command"], alt["native_commands"][i], i, alt.get("insertions", [])
            )
        ):
            continue
        # Unity records the native PUTIN animation as PUTBACK. The command
        # and both instance IDs were checked against the exact prefix above.
        recorded = list(windows(base))
        markers = [(a, b) for n, v, a, b in recorded if n == i and v == "PUTBACK"]
        if len(markers) != 1 or not 0 <= markers[0][0] < markers[0][1]:
            continue
        if row["action"] == "putin":
            grabs = [(a, b) for n, v, a, b in recorded if n == i - 1 and v == "GRAB"]
            if len(grabs) != 1 or not 0 <= grabs[0][0] < grabs[0][1] < markers[0][0]:
                continue
        audit = file(".audit").read_bytes()
        if sha256(audit).hexdigest() != records[0]["audit_sha256"]:
            continue
        subject = row["subject"].rsplit("_", 1)[1]
        tag = "reach-result" if source in ("reach", "inward", "outward") else "wrist-candidate"
        if source in ("leftstep", "rightstep"):
            tag = "clearance-step"
        from .clearance import TURNS, turn_samples

        if source in TURNS:
            tag = "carry-turn"
        receipts = [
            fields
            for line in audit.decode().splitlines()
            if (fields := line.split("\t"))[0] == tag
            and len(fields) >= 5
            and fields[2] == subject
            and fields[1].isdigit()
            and (int(fields[1]) == i if source in TURNS else int(fields[1]) < i)
            and (source != "wrist" or fields[-1] == "True")
        ]
        if not receipts:
            continue
        with gzip.open(file(".graph.gz")) as f:
            if digest(json.load(f)) != row["reset"]:
                continue
        trace = file(".tsv.gz")
        data = scan.load(trace)
        if data is None:
            continue
        proposed = dict(
            row,
            source=source,
            audit=records[0]["audit_sha256"],
            trace=sha256(trace.read_bytes()).hexdigest(),
            grasp_trial={
                "original": row["trace"],
                "subject": subject,
                "receipt": receipts[-1],
                "window": markers[0],
            },
        )
        if source in TURNS:
            from .clearance import measured_turn

            grabs = [n for n, event in enumerate(row["events"]) if event == ["grab", [row["subject"]]]]
            if len(receipts) != 1 or not grabs:
                continue
            proposed["grasp_trial"].update(grab=grabs[-1], turn=turn_samples(data, subject, i, source))
            if not measured_turn(proposed, proposed["grasp_trial"]):
                continue
        proposed["measurement"] = trial(
            client, data, i, proposed, identities(row), retained
        )
        if proposed["measurement"] and valid(proposed, scene) and evaluate(proposed):
            row.update(proposed)
            return trace
    return None
