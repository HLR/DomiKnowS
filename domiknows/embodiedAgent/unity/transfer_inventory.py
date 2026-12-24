"""Audit material bindings for carried objects, including disabled colliders."""

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def bindings(path, targets):
    live = defaultdict(set)
    parts = {}
    with gzip.open(path, "rt") as source:
        for line in source:
            if line.startswith("live\t"):
                fields = line.rstrip().split("\t")
                live[fields[1]].add(tuple(fields[6:9]))
            elif line.startswith("part\t"):
                fields = line.rstrip().split("\t")
                if fields[6] == "False" and fields[2] in targets:
                    parts[fields[1]] = fields[2]
    return {
        i: [
            {"part": part, "material": mat, "mass": mass, "mesh": mesh}
            for part, owner in parts.items()
            if owner == i
            for mat, mass, mesh in sorted(live[part])
        ]
        for i in targets
    }


def inspect(root, probes):
    groups = defaultdict(list)
    for plan, case in probes.items():
        for index, op in case["operations"].items():
            if op["rule"] != "transfer_compatible":
                continue
            targets = re.findall(r"\((?:\d+\.)?(\d+)\)", op["command"])
            for sample in op["sources"]:
                folder = sample["source"]
                suffix = (
                    "-op" + index
                    if folder in ("extra", "isolated30", "appliance30")
                    else ""
                )
                path = root / folder / (plan + suffix + ".tsv.gz")
                if path.is_file():
                    groups[path].append((plan, int(index), targets))
    for path, requests in groups.items():
        rows = bindings(path, {i for _, _, targets in requests for i in targets})
        for plan, index, ids in requests:
            yield {
                "plan": plan,
                "index": index,
                "trace": str(path.relative_to(root)),
                "payload": rows[ids[0]],
                "receiver": rows[ids[1]] if len(ids) > 1 else [],
                "diagnostic_only": True,
            }


if __name__ == "__main__":
    import sys

    for row in inspect(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())):
        print(json.dumps(row))
