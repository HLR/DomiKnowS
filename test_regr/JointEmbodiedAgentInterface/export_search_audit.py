"""Export a native search replay to CSV and summarize its repair attempts."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.replay.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        parser.error("empty replay")
    fields = ("trials", "blocked", "finished", "scheduled", "repair_trials")
    totals = {key: sum(row[key] for row in rows) for key in fields}
    print(len(rows), "tasks", totals)
    print("No repair attempts", sum(row["repair_trials"] == 0 for row in rows))
    print("No scheduled actions", sum(row["scheduled"] == 0 for row in rows))
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
