import csv, json, hashlib, sys
from pathlib import Path
from collections import Counter

d = Path(__file__).parent
sys.path.insert(0, str(d.resolve().parent))
before = d.parent / "replay_native_vh46_20261226"


def table(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    data = {(x["plan"], x["index"], x["rule"]): x for x in rows}
    assert len(rows) == len(data)
    return data


assert (d / "vh47route/scripts13.json").read_bytes() == (
    before / "vh46cal/scripts13.json"
).read_bytes()
a = table(before / "outstanding.csv")


def checks(mode):
    rows = list(map(json.loads, (d / "finalops" / (mode + ".jsonl")).open()))
    assert len({r["plan"] for r in rows}) == len(rows) == 207
    out = {}
    for row in rows:
        for c in row["checks"]:
            key = row["plan"], str(c["operation"]), c["rule"]
            assert out.setdefault(key, c["status"]) == c["status"]
    return out


now = checks("standalone")
assert now == checks("joint") and set(now.values()) == {"passed", "unknown"}
ops = table(before / "operations.csv")
assert len(a) == 111 and len(ops) == 457 and ops.keys() == now.keys()
profile = json.loads((d / "final/calibrated-reconstruction.json").read_text())["profile"]
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid, evaluate

b = {}
raw=table(d/"vh47route/remaining.csv")
assert all(ops[k]["command"]==v["command"] for k,v in raw.items())
for k, status in now.items():
    plan, i, rule = k
    scene = profile["scenes"][plan]
    r = scene.get("calibrated_trials", {}).get(i)
    ops[k].update(
        baseline="unknown" if k in a else "passed",
        calibrated=status,
        trial_passed=bool(r and r["rule"] == rule),
    )
    if status == "unknown":
        if k in a:
            b[k]=raw[k]
        else:
            samples=sum(v["contact_samples"] for v in scene["probe"]["operations"][i]["sources"])
            assert samples>0, k
            b[k]=dict(plan=plan,index=i,rule=rule,command=ops[k]["command"],source="reconstructed30",finding=f"New native sweep contacts in {samples} samples")
    elif k in a:
        assert (
            r and valid(r, scene) and evaluate(r) and r["command"] == ops[k]["command"]
        )
print("reopened", b.keys() - a.keys())
print("pending", len(b), len({k[0] for k in b}), Counter(k[2] for k in b))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


write(d / "operations.csv", list(ops.values()))
write(d / "outstanding.csv", list(b.values()))
write(d / "changes.csv", [ops[k] for k in sorted(a.keys() ^ b.keys())])
for k in sorted(a.keys() - b.keys()):
    print(k[:2], ops[k]["command"])
    assert ops[k]["calibrated"] == "passed"





