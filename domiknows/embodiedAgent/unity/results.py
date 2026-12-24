"""Cross-check every operation request against the live recorder, never against a guessed time."""
import gzip
import json
from pathlib import Path
import sys
if __package__:
    from .telemetry import summarize
else:
    from telemetry import summarize


def collect(root, requests):
    for key, ops in requests.items():
        record = json.loads((root / (key+".json")).read_text())
        if (record["key"] != key or record["requests"] != ops or
                record["diagnostic_only"] is not True):
            raise ValueError("Mismatched guard replay")
        path = root / (key+".tsv.gz")
        trace = {}
        if path.exists():
            with gzip.open(path, "rt") as file:
                trace = summarize(file)
        markers = trace.get("actions", [])
        for op in record["requests"]:
            index = op["index"]
            verb = op["command"].split("]")[0][1:].upper()
            matching = [m for m in markers if m[0]==index and m[1].upper()==verb]
            if index >= record["submitted"]:
                status = "blocked" if record["blocked"] else "no_scene"
            elif not matching:
                status = "no_matching_marker"
            elif len(matching)!=1 or not trace["ended"] or record["status"]!="completed":
                status = "incomplete"
            else:
                status = "recorded"
            op.update(observation=status, start_ticks=[m[2] for m in matching])
        yield dict(key=key, trace=trace, requests=record["requests"], status=record["status"],
                   submitted=record["submitted"], blocked=record["blocked"], modified=record.get("modified"),
                   message=record.get("message"), diagnostic_only=True)


if __name__ == "__main__":
    for result in collect(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())):
        print(json.dumps(result))
