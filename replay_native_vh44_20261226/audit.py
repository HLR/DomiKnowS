import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

d = Path(__file__).parent
before = d.parent / "replay_fresh_native_20261226"
prior = d.parent / "replay_native_vh43_20261225"


def rows(p):
    return list(map(json.loads, p.read_text().splitlines()))


def table(p):
    return {(r["plan"], r["index"], r["rule"]): r for r in csv.DictReader(p.open())}


assert (d / "raw/scripts13.json").read_bytes() == (
    prior / "scripts13.json"
).read_bytes()
assert (
    hashlib.sha256((d / "raw/calibrated-reconstruction.json").read_bytes()).hexdigest()
    == "358c195a2419530b9b0ff615274fa7c60cee99dfd6b4f97a4db5be10c1ba2ef9"
)
a = table(prior / "outstanding.csv")
for i in ("16", "19"):
    assert (
        json.loads((before / "calibrated-reconstruction.json").read_text())["profile"][
            "scenes"
        ]["837_2"]["calibrated_trials"][i]["measurement"]["settled"]
        == 9
    )
    del a["837_2", i, "transfer_compatible"]
b = table(d / "raw/remaining.csv")
ops = table(d / "raw/operations.csv")
assert (
    len(ops) == 457
    and len(a) == 136
    and len(b) == 125
    and b.keys() <= a.keys() <= ops.keys()
)
assert all(ops[k]["command"] == v["command"] for k, v in a.items())
with (d / "changes.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=next(iter(ops.values())).keys())
    w.writeheader()
    for k in sorted(a.keys() - b.keys()):
        assert ops[k]["calibrated"] == "passed"
        print(k[:2], ops[k]["command"])
        w.writerow(ops[k])
ig = rows(d / "ig.jsonl")
jobs = json.loads((d / "jobs.json").read_text())
ref = {
    r["reference"]
    for r in csv.DictReader((before / "pending.csv").open())
    if r["benchmark"] == "BEHAVIOR"
}
assert len(jobs) == len(ref) == 98
assert {r["key"] for r in ig} == ref == {j["key"] for j in jobs}
details = []
for j in jobs:
    *steps, end = [r for r in ig if r["key"] == j["key"]]
    assert end["done"] and len(steps) == len(j["actions"])
    for i, (r, (action, t)) in enumerate(zip(steps, j["actions"])):
        assert (
            r["index"] == i
            and r["action"] == action
            and r["target"]
            in (
                t,
                t.replace("t_shirt_", "t-shirt_"),
                t.replace("shelf_31_room_floor", "shelf_31,room_floor"),
            )
        )
        assert r["prefix_ok"] == all(x["executed"] for x in steps[:i])
    details.append(
        dict(
            reference=j["key"],
            executed=sum(r["executed"] for r in steps),
            total=len(steps),
            goal=end["goal"],
            motor=" ".join(r["motor"]["status"] for r in steps if "motor" in r),
            placements=" ".join(r["settle"]["status"] for r in steps if "settle" in r),
        )
    )
with (d / "ig.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=details[0].keys())
    w.writeheader()
    w.writerows(details)
print(
    "Goals",
    sum(r["goal"] for r in details),
    "all actions and goal",
    sum(r["goal"] and r["executed"] == r["total"] for r in details),
)
for key in ("motor", "settle"):
    print(key, Counter(r[key]["status"] for r in ig if key in r))
print(
    "urdfs",
    len(set(r["urdf"] for r in ig if "urdf" in r)),
    "steps",
    sum("urdf" in r for r in ig),
)
assert not any(r.get("materials") or r.get("contact_materials") for r in ig)
assert (
    rows(d / "flasks.jsonl") == rows(before / "flasks.jsonl")
    and len(rows(d / "flasks.jsonl")) == 100
)
release = json.loads((d / "release/calibrated-reconstruction.json").read_text())
scene = release["profile"]["scenes"]["772_1"]
fresh = scene["calibrated_trials"]
a2 = b.copy()
for i in ["17", "18", "21", "24"]:
    key = ("772_1", i, "transfer_compatible")
    op = a2.pop(key)
    r = fresh[i]
    assert (
        r["command"] == op["command"]
        and r["measurement"]["settled"] == 9
        and r["measurement"]["retained"]
    )
    print(i, r["command"], r["measurement"]["samples"], r["measurement"]["drift"])
assert len(a2) == 121 and len({k[0] for k in a2}) == 47
with (d / "outstanding.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=next(iter(a2.values())).keys())
    w.writeheader()
    for k, item in sorted(a2.items()):
        if k[0] == "26_1" and k[1] == "9":
            diagnostic = json.loads((d / "cup.sh.log").read_text().splitlines()[-1])
            assert (
                diagnostic["plan"] == "26_1"
                and diagnostic["index"] == 9
                and not diagnostic["passed"]
                and diagnostic["measurement"]["blocker"] == "kitchencounter"
            )
            item = dict(
                item, finding="Recovered grasp, transfer blocked by kitchen counter"
            )
        w.writerow(item)
with (d / "operation-changes.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["plan", "index", "rule", "command", "previous_finding", "new_source"])
    for k in sorted(a.keys() - a2.keys()):
        w.writerow(
            [
                *k,
                a[k]["command"],
                a[k]["finding"],
                "vh44"
                if k in a.keys() - b.keys()
                else "additional reach and retained placements",
            ]
        )
print("remaining operations", Counter(k[2] for k in a2))
