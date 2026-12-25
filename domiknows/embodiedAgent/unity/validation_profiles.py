"""Planning profiles for evidence from the original graph and a calibrated reset."""

import gzip
import json
import math
import re
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from .historical import SCENE_SHA
from .session import digest

ORIGINAL = "original-benchmark"
CALIBRATED = "calibrated-reconstruction"
PROFILES = (ORIGINAL, CALIBRATED)


def simple_event(line):
    m = re.fullmatch(r"\[(\w+)\] <(\w+)> \((?:\d+\.)?(\d+)\)", line)
    if not m:
        return None
    return [m[1].lower(), [m[2].lower() + "_" + m[3]]]


def qualifies(scene, index, r):
    """Bounded external clearance only in the represented cabinet reset."""
    op = scene["probe"]["operations"][str(index)]
    h = r["history"]
    motion = r["motion"]
    avatar = r["avatar"]
    path = r["commands"]
    if (
        len(path) != index + 1
        or path[-1] != op["command"]
        or op["rule"] != "necessary_sweep_clear"
        or not re.fullmatch(r"\[OPEN\] <cupboard> \((?:\d+\.)?\d+\)", path[-1])
        or any(
            not simple_event(c) or simple_event(c)[0] not in ("walk", "find")
            for c in path[:-1]
        )
    ):
        return False
    samples = [s for s in op["sources"] if s["source"] == h["source"]]
    if len(samples) != 1:
        return False
    sample = samples[0]
    if (
        h["scene_sha256"] != SCENE_SHA
        or h["source"] != "isolated30"
        or h["index"] != index
        or not h["trace_sha256"]
        or h["reset"] != scene["geometry"]
        or sample["reset"] != h["reset"]
        or h["audit_sha256"] != sample["audit_sha256"]
        or not r["completed"]
        or not r["opened"]
        or not r["unmodified_indices"]
        or sample["observed"] != ["cupboard"]
        or sample["boxes"] != 2
        or sample["samples"] <= 0
        or any(s["contact_samples"] for s in op["sources"])
    ):
        return False
    if (
        motion["index"] != sample["native_index"]
        or avatar["index"] != motion["index"]
        or motion["command"] != path[-1]
        or avatar["command"] != path[-1]
        or motion["marker"] != "OPEN"
        or avatar["marker"] != "OPEN"
        or motion["missing"]
        or motion["omissions"]
        or motion["dynamic"]
        or motion["fixed"] <= 0
        or avatar["missing"]
        or avatar["skin_errors"]
        or avatar["coverage_changes"]
        or avatar["interval_candidates"]
        or avatar["other_moving"]
        or avatar["dynamic_candidates"]
        or avatar["animated_parts"]
        or avatar["frames"] < 2
        or avatar["comparisons"] <= 0
        or not 0.001 < avatar["sampled_gap_m"] < math.inf
    ):
        return False
    parts = h["parts"]
    if (
        len(parts) != 18
        or len({p["historical_id"] for p in parts}) != 18
        or any(
            not 0 <= p["reset_error_m"] <= 0.00001
            or "/PRE_FUR_Kitchen_cabinets_08/" not in p["path"]
            for p in parts
        )
    ):
        return False
    moving = {p["part"]: p for p in parts if p["moving"]}
    tracks = motion["tracks"]
    if not (
        len(moving) == motion["moving"] == len(tracks) == 2
        and {str(t["part"]) for t in tracks} == set(moving)
        and {p["historical_id"] for p in moving.values()} == {793534726, 1933457770}
    ):
        return False
    for t in tracks:
        p = moving[str(t["part"])]
        if (
            t["external"] != "bounded"
            or t["shape"] != "box"
            or t["first"]
            or t["peaks"]
            or p["frames"] < 2
            or t["samples"] < 2
            or not 0 <= t["max_step_m"] < t["gap_m"] - 0.001 - 2 * p["reset_error_m"]
        ):
            return False
    return True


def records(root, plans, history, coverage):
    """Pair the historical reconstruction with the selected physical trace."""
    by_key = {}
    for a in history:
        key = a["plan"], a["index"], a["source"]
        if key in by_key:
            raise ValueError("Duplicate historical trace")
        by_key[key] = a
    for task in coverage:
        k = task["plan"]
        for row in task["records"]:
            i = row["index"]
            h = by_key.get((k, i, row["source"]))
            if (
                not h
                or h["source"] != "isolated30"
                # This fast path only validates historical OPEN. CLOSE needs
                # its own motion, end state and matching prior OPEN in trials.
                or not row["command"].startswith("[OPEN] <cupboard> ")
            ):
                continue
            base = root / h["source"] / (k + "-op" + str(i))

            def load(ext, base=base):
                return json.loads(Path(str(base) + ext).read_text())

            trace = Path(str(base) + ".tsv.gz")
            with gzip.open(str(base) + ".graph.gz") as stream:
                reset = json.load(stream)
            if (
                trace.relative_to(root).as_posix() != row["trace"]
                or digest(reset) != h["reset"]
                or sha256(trace.read_bytes()).hexdigest() != h["trace_sha256"]
                or sha256(Path(str(base) + ".audit").read_bytes()).hexdigest()
                != h["audit_sha256"]
            ):
                raise ValueError("Historical trace or reset mismatch")
            result = load(".json")
            repair = load(".repair.json")
            states = load(".ss_script.json")["states"]
            opened = [
                o["open"]
                for s in states
                for o in s["objects"]
                if o.get("type") == "kitchencabinets"
            ]
            if result["key"] != k or row["command"] != plans[k][i]:
                raise ValueError("Wrong trace")
            yield (
                k,
                str(i),
                {
                    "history": h,
                    "commands": plans[k][: i + 1],
                    "motion": row["motion"],
                    "avatar": row["avatar"],
                    "completed": result["status"] == "completed"
                    and result["submitted"] == i + 1,
                    "opened": opened == [False, True],
                    "unmodified_indices": repair["indices"] == list(range(i + 1))
                    and not repair["layout"]
                    and not repair["removed"],
                },
            )


def validation_profile(envelope, scope, rows):
    from .reconstruction import AUDITED, Reconstruction

    if (
        scope not in PROFILES
        or Reconstruction(envelope).version != AUDITED
        or "validation" in envelope["profile"]
    ):
        raise ValueError("Expected unscoped audited inventory")
    payload = deepcopy(envelope["profile"])
    payload["validation"] = scope
    for key, index, r in rows:
        scene = payload["scenes"][key]
        if r["history"]["plan"] != key or index in scene.get("cabinet", {}):
            raise ValueError("Duplicate or mismatched history")
        scene.setdefault("cabinet", {})[index] = deepcopy(r)
    return {"profile": payload, "sha256": digest(payload)}


def build(folder):
    """Compile both envelopes from a single trusted replay directory."""
    from .reconstruction import Reconstruction, audited_profile

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    def lines(name):
        return [
            json.loads(v)
            for v in (folder / (name + ".jsonl")).read_text().splitlines()
            if v.startswith("{")
        ]

    audited = audited_profile(
        load("model"), load("run_manifest"), load("materials"), probes=load("probes")
    )
    rows = list(
        records(
            folder / "batch/virtualhome",
            load("scripts13"),
            lines("historical"),
            lines("coverage"),
        )
    )
    for name in PROFILES:
        data = validation_profile(audited, name, rows)
        bundle = Reconstruction(data)
        print(name, len(bundle.scenes), bundle.sha256)
        (folder / (name + ".json")).write_text(json.dumps(data, allow_nan=False))
    for k, i, row in rows:
        print(k, i, qualifies(audited["profile"]["scenes"][k], int(i), row))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
