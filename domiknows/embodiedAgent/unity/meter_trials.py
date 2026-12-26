"""Match a native plate dosing recording to a single calibrated operation."""

import gzip
import json
from hashlib import sha256

from .calibrated_fixtures import identities
from .live_actions import native_window
from .metered_release import bound_dose
from .session import digest


def candidate(root, row, scene):
    if identities(row) != ("dish_soap", "plate") or row["action"] != "putback":
        return None
    plan, index = row["plan"], row["index"]
    for folder in ("meter", "face"):
        trial = read_candidate(root, root / folder / f"{plan}-op{index}", row, scene)
        if trial is not None:
            return trial
    return None


def read_candidate(root, base, row, scene):
    plan, index = row["plan"], row["index"]

    def read(ext):
        return base.with_suffix(ext).read_bytes()

    if not base.with_suffix(".json").exists():
        return None
    result = json.loads(read(".json"))
    if (
        result.get("status") != "completed"
        or result.get("key") != plan
        or result.get("diagnostic_only") is not True
        or result.get("prefix_only") is not True
        or result.get("submitted") != index + 1
    ):
        return None
    repair = json.loads(read(".repair.json"))
    spec = repair.get("metered_release")
    if (
        not spec
        or repair.get("drives") != [spec]
        or not repair.get("geometry_search")
        or repair.get("diagnostic_only") is not True
    ):
        return None
    reset = json.loads(gzip.decompress(read(".graph.gz")))
    graph = json.loads((root / "inputs" / f"{plan}.json").read_bytes())
    if digest(reset) != scene["geometry"] or digest(graph) != scene["graph"]:
        return None
    commands = repair["native_commands"]
    native = len(commands) - 1
    markers = [
        line
        for line in read(".ftaa_script.txt").decode().splitlines()
        if line.startswith(f"{native} ")
    ]
    if not native_window(markers, native, "PUTBACK"):
        return None
    wanted = {int(x.rsplit("_", 1)[1]) for x in (row["subject"], row["destination"])}

    def articles(data):
        return [n for n in data["nodes"] if n["id"] in wanted]

    def identity(data):
        return {
            n["id"]: (n["class_name"].replace("_", ""), sorted(n["properties"]))
            for n in articles(data)
        }

    if (
        len(articles(graph)) != 2
        or len(articles(reset)) != 2
        or identity(graph) != identity(reset)
        or any(str(n) in result.get("proxies", {}) for n in wanted)
    ):
        return None
    raw = read(".audit")
    trace = read(".tsv.gz")
    if not gzip.decompress(trace).strip():
        return None
    trial = dict(
        row,
        source="meter",
        trace=sha256(trace).hexdigest(),
        audit=sha256(raw).hexdigest(),
    )
    trial["measurement"] = {
        "commands": commands,
        "indices": repair["indices"],
        "articles": articles(graph),
        "spec": spec,
        "record": raw.decode(),
        "trace": trial["trace"],
        "reset": trial["reset"],
        "markers": markers,
    }
    if bound_dose(trial):
        return trial
    return None
