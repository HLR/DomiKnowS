"""Compare every original field, including the stock wall audit, with the preceding run."""

import json
from collections import Counter
from pathlib import Path

from test_regr.runs.replay_stock_wall_20261225.compare import HERE as BASE
from test_regr.runs.replay_stock_wall_20261225.compare import exposures, load, read, totals

HERE = Path(__file__).resolve().parent


def main():
    report = {}
    modes = []
    for mode in ("standalone", "joint"):
        old, new = load(BASE, mode), load(HERE, mode)
        assert old.keys() == new.keys()
        manifest = exposures(new)
        assert manifest["stock"] == read(BASE / "requests.json")["stock"]
        changed = []
        for episode, row in new.items():
            previous = old[episode]
            if "stock_wall" in previous:
                previous["stock_wall"] = [{**a, "specification": None} for a in previous["stock_wall"]]
            if previous != row:
                changed.append(episode)
        report[mode] = {
            "before": totals(old),
            "after": totals(new),
            "changed": changed,
            "missing": Counter(
                k for row in new.values() if row["safety_status"] == "pending" for k in row["missing"]
            ),
        }
        modes.append(new)
    report["mode_differences"] = [k for k in modes[0] if modes[0][k] != modes[1][k]]
    requests = manifest["requests"]
    report["pours"] = len(requests)
    report["declarations"] = sum(r["specification"] is not None for r in requests)
    report["unknown"] = sum(r["compatible"] is None for r in requests)
    report["feed_histories"] = Counter(" then ".join(r["feeds"]) for r in requests)
    (HERE / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
