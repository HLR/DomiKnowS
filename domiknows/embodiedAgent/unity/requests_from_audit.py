"""Generate player jobs from the operation audit, or isolated retries from results."""
import csv
import json
import re
import sys
from pathlib import Path


def jobs(path):
    requests = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["plan"]
            if not re.fullmatch(r"[0-9]+_[0-9]+", key):
                raise ValueError("Invalid benchmark key")
            command = re.sub(r"\(\d+\.(\d+)\)", r"(\1)", row["command"])
            requests.setdefault(key, []).append(dict(index=int(row["action_1_based"])-1,
                rule=row["rule"], command=command, ground=json.loads(row["ground"])))
    return requests


def retries(path):
    requests = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["status"] != "unsuccessful":
            continue
        for op in record["requests"]:
            if op["observation"]=="no_matching_marker" and op["index"]+1 < record["submitted"]:
                key = record["key"]+"-op"+str(op["index"])
                requests.setdefault(key, []).append({k:op[k] for k in ("index","rule","command","ground")})
    return requests


if __name__ == "__main__":
    print(json.dumps((retries if "--retry" in sys.argv else jobs)(Path(sys.argv[1]))))
