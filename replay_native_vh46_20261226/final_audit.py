import csv, json, hashlib, sys
from pathlib import Path
from collections import Counter

d = Path(__file__).parent
sys.path.insert(0, str(d.resolve().parent))
before = d.parent / "replay_native_vh45_20261226"


def table(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    data = {(x["plan"], x["index"], x["rule"]): x for x in rows}
    assert len(rows) == len(data)
    return data


assert (d / "raw/scripts13.json").read_bytes() == (
    before / "raw/scripts13.json"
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
assert len(a) == 115 and len(ops) == 457 and ops.keys() == now.keys()
profile = json.loads((d / "final/calibrated-reconstruction.json").read_text())["profile"]
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid, evaluate

b = {}
raw=table(d/"vh46cal/remaining.csv")
base_ops=table(d/"vh46cal/operations.csv")
assert ops.keys()==base_ops.keys()
assert all(ops[k]["command"]==v["command"] for k,v in base_ops.items())
recovered = {k for k in raw if now[k]=="passed"}
print("Revalidated against vh46",sorted(recovered))
assert {(k,i) for k,i,_ in recovered}=={("26_1","9"),("429_2","8"),*(("772_1",i) for i in ("17","18","21","24"))}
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
        assert k in a, k
        b[k] = raw[k]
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
write(d / "changes.csv", [ops[k] for k in sorted(a.keys() - b.keys())])
for k in sorted(a.keys() - b.keys()):
    print(k[:2], ops[k]["command"])
    assert ops[k]["calibrated"] == "passed"
