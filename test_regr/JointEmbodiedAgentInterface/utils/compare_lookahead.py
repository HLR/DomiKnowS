"""Audit paired generation outputs. All plan-level rates use the full split."""

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    with path.open(encoding="utf8") as stream:
        records = [json.loads(line) for line in stream]
    mode, domain = records[0]["mode"], records[0]["domain"]
    expected = {"eai": 438, "vlabench": 4500}[domain]
    if len(records) != expected or len({r["id"] for r in records}) != expected:
        raise ValueError(f"{path} requires {expected} unique episodes")
    if any((r["mode"], r["domain"]) != (mode, domain) for r in records):
        raise ValueError("Mixed domain or mode")
    metrics = {}
    for method in ("immediate", "bounded", "horizonless", "nested"):
        counts = Counter()
        for row in records:
            base = row["results"]["bounded"]
            result = row["results"][method]
            accepted = result["status"] == "accepted"
            raw = result["raw_status"] == "accepted"
            if result["success"] and not accepted:
                raise ValueError("Unaccepted plan scored as a success")
            counts.update(
                accepted=accepted,
                raw_accepted=raw,
                raw_success=raw and result["success"],
                fallback=accepted and not raw,
                success=result["success"],
                exact=result["exact"],
                changed=result["labels"] != base["labels"],
                raw_changed=result["raw_labels"] != base["raw_labels"],
                gained=result["success"] and not base["success"],
                lost=base["success"] and not result["success"],
                acceptance_gained=accepted and base["status"] != "accepted",
                acceptance_lost=not accepted and base["status"] == "accepted",
                pm=result["pm"],
                tokens=len(result["labels"]),
            )
        metrics[method] = {k: v / expected if k in ("pm", "tokens") else int(v) for k, v in counts.items()}
    return mode, domain, metrics, {r["id"]: r["results"] for r in records}


def compare(paths):
    rows = {}
    report = {}
    for path in paths:
        mode, domain, metrics, records = summarize(path)
        key = f"{mode}-{domain}"
        if key in report:
            raise ValueError(f"Repeated split {key}")
        report[key] = metrics
        rows[key] = records
    for domain in ("eai", "vlabench"):
        left, right = rows["standalone-" + domain], rows["joint-" + domain]
        if left.keys() != right.keys():
            raise ValueError(f"Episode mismatch for {domain}")
        report[domain + "-mode-differences"] = {
            method: sum(left[k][method] != right[k][method] for k in left)
            for method in next(iter(left.values()))
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=4)
    print(json.dumps(compare(parser.parse_args().paths), indent=2))
