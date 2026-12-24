"""Aggregate completed player output with a strict check for omitted plans."""
import gzip
import json
from pathlib import Path
import sys
if __package__:
    from .telemetry import summarize
else:
    from telemetry import summarize


def collect(root, prefix, full="instrumented12"):
    folder = root / "virtualhome"
    seen = set()
    for row in json.loads((root / "pending294.json").read_text()):
        if row["source"] != "vh":
            continue
        key = row["key"]
        if key in seen:
            raise ValueError("Duplicate plan")
        seen.add(key)
        result = json.loads((folder / full / (key+".json")).read_text())
        if prefix:
            if not str(result.get("message")).startswith("Error parsing script: Requested value"):
                continue
            result = json.loads((folder / "prefix12" / (key+".json")).read_text())
        if result["key"] != key or bool(result.get("prefix_only")) != prefix:
            raise ValueError("Mismatched plan")
        path = folder / ("prefix12" if prefix else full) / (key+".tsv.gz")
        if path.exists():
            with gzip.open(path, "rt") as trace:
                try:
                    result["trace"] = summarize(trace)
                except ValueError as exc:
                    if full not in ("reconstructed18","reconstructed20","reconstructed22","reconstructed24","reconstructed28","reconstructed30") or result["status"] != "unsuccessful":
                        raise
                    result["discarded_trace"] = str(exc)
        if result["status"] == "completed" and not result.get("trace", {}).get("ended"):
            raise ValueError("Missing complete trace for "+key)
        yield result


if __name__ == "__main__":
    for record in collect(Path(sys.argv[1]), "--prefix" in sys.argv,
                          "reconstructed30" if "--v7" in sys.argv else "reconstructed28" if "--v6" in sys.argv else "reconstructed24" if "--v5" in sys.argv else "reconstructed22" if "--v4" in sys.argv else
                          "reconstructed20" if "--v3" in sys.argv else
                          "reconstructed18" if "--v2" in sys.argv else
                          "reconstructed16" if "--reconstruct" in sys.argv else
                          "full14" if "--full" in sys.argv else "instrumented12"):
        print(json.dumps(record))
