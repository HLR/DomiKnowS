"""Join on unique reference IDs and compare every replay field and transition fingerprint."""
from collections import Counter
import json
from pathlib import Path

here = Path(__file__).parent

def read(path, key):
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    selected = [r for r in rows if key in r]
    result = {r[key]: r for r in selected}
    assert len(result) == len(selected), path
    return result

def compare(left, right, exclude=()):
    assert left.keys() == right.keys(), len(left.keys() ^ right.keys())
    diffs = {}
    for key, a in left.items():
        b = right[key]
        changed = sorted(k for k in (a.keys() | b.keys()) - set(exclude)
                         if k not in a or k not in b or a[k] != b[k])
        if changed:
            diffs[key] = changed
    return diffs

def main(key, size):
    baseline = read(here/"before.jsonl",key)
    assert len(baseline) == size
    modes = {}
    stats = {}
    for mode in ("standalone", "joint"):
        filename = mode+"receipts" if key == "task_id" else "standalonevlabench" if mode == "standalone" else "joint"
        rows = read(here/(filename+".jsonl"),key)
        modes[mode] = rows
        archived = read(here.parent/"replay_document_bindings_20261225"/("bench-"+mode+".jsonl"),key)
        result = stats[mode] = dict(total=len(rows), reasons=Counter(r["reason"] for r in rows.values()),
             traces=sum(len(r["trace"]) for r in rows.values()),
             prior=compare(archived,rows,["trace"]), snapshot=compare(baseline,rows,["mode","policy"]))
        if key == "episode_id":
            result["seven"] = compare(read(here.parent/"replay_seven_vla_20261226"/(mode+".jsonl"),key),rows,["trace"])
        changed = [(identity,step+1,old[:2],old[2],new[2])
                   for identity, row in rows.items()
                   for step,(old,new) in enumerate(zip(baseline[identity]["trace"],row["trace"])) if old != new]
        assert all(len(row["trace"]) == len(baseline[i]["trace"]) for i,row in rows.items())
        result["changed_steps"] = changed
        print(mode,key,{k:v if k=="reasons" or not isinstance(v,dict) else len(v) for k,v in result.items()})
    stats["across_modes"] = compare(modes["standalone"], modes["joint"], ["mode","policy"])
    print("disagreements", len(stats["across_modes"]))
    (here/(key+".json")).write_text(json.dumps(stats,indent=2))

if __name__ == "__main__":
    main("task_id",438)
    main("episode_id",4500)
    inputs = json.loads((here/"inputs.json").read_text())
    old = json.loads((here.parent/"replay_seven_vla_20261226"/"inputs.json").read_text())
    assert len(inputs) == 4500 and inputs == old
    assert set(inputs) == set(read(here/"joint.jsonl","episode_id"))
    print("Identical visual input audit",len(inputs),len({i["task"] for i in inputs.values()}))
