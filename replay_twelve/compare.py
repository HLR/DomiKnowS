"""Audit both modes against the preceding source-identity replay."""
from collections import Counter
import json
from pathlib import Path
import sys

here = Path(__file__).parent
before = here.parent / "replay_shared_effects_20261226"


def read(path, key):
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.endswith("\n")]
    selected = [r for r in rows if key in r]
    result = {r[key]: r for r in selected}
    assert len(result) == len(selected), path
    return result


def compare(domain, suffix=""):
    key, size = ("task_id",438) if domain=="eai" else ("episode_id",4500)
    modes, results = {}, {}
    for mode in ("standalone","joint"):
        previous = mode+"receipts" if domain=="eai" else "joint" if mode=="joint" else "standalonevlabench"
        baseline = read(before/(previous+".jsonl"),key)
        current = read(here/(mode+domain+suffix+".jsonl"),key)
        assert current.keys()==baseline.keys() and len(current)==size,(mode,domain,len(current))
        modes[mode] = current
        changes = {}
        for identifier, old in baseline.items():
            row = current[identifier]
            changed = [k for k in row.keys()|old.keys() if k != "trace" and old.get(k)!=row.get(k)]
            if old["trace"] != row["trace"]:
                changed.append("trace")
            if changed:
                changes[identifier]=changed
        results[mode]=dict(episodes=len(current),outcomes=Counter(r["reason"] for r in current.values()),
                           transitions=sum(len(r["trace"]) for r in current.values()),changes=changes)
        print(mode,domain,results[mode] | {"changes":len(changes)},list(changes.items())[:4])
    results["disagreements"]=[k for k,row in modes["standalone"].items()
                              if any(row[t]!=modes["joint"][k][t] for t in ("reason","index","trace"))]
    print("mode disagreements",len(results["disagreements"]))
    (here/(domain+".json")).write_text(json.dumps(results,indent=2))
    if domain=="vlabench":
        inputs=json.loads((here/"inputs.json").read_text())
        assert inputs==json.loads((before/"inputs.json").read_text())
        assert inputs.keys()==modes["joint"].keys()
        print("matched hashes",len(inputs),len({r["task"] for r in inputs.values()}))


if __name__=="__main__":
    compare(*sys.argv[1:])
