import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

d = Path(__file__).parent
before = d.parent / "replay_native_vh46_20261226"
prior = d.parent / "replay_native_vh43_20261225"


def rows(p):
    return list(map(json.loads, p.read_text().splitlines()))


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


def by_index(data):
    index = {(r["key"], r.get("index")): r for r in data}
    assert len(index) == len(data)
    return index


old = by_index(rows(before / "ig.jsonl"))
current = by_index(ig)
assert current.keys() == old.keys()
for f in ("executed", "goal", "prefix_ok", "action", "target"):
    print(f, "changes", sum(old[k].get(f) != r.get(f) for k, r in current.items()))
for f in ("motor", "settle"):
    print(
        f,
        "status changes",
        sum(
            old[k].get(f, {}).get("status") != r.get(f, {}).get("status")
            for k, r in current.items()
        ),
    )
probes = []
for r in ig:
    if "motor" not in r:
        continue
    m = r["motor"]
    probes.append(
        dict(
            reference=r["key"],
            index=r["index"],
            fixture=r["target"],
            status=m["status"],
            tick=m["ticks"],
            gap_mm=m["minimum_m"] * 1000,
            contact="mount"
            if m.get("parent_hit")
            else "same body"
            if m.get("same_body")
            else "external",
            links=" | ".join(m.get("links", [])),
            shape_counts=m.get("shapes"),
        )
    )
print("obstacle", Counter(p["contact"] for p in probes))
print("initial hits", sum(p["tick"] == 0 for p in probes))
with (d / "sweeps.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=probes[0].keys())
    w.writeheader()
    w.writerows(probes)
vla = rows(d / "flasks.jsonl")
response = [r["response"] for r in vla]
assert len(response) == 100 and vla == rows(before / "flasks.jsonl")
print(
    "identical response settings",
    len({json.dumps(x, sort_keys=True) for x in response}) == 1,
)
print(response[0])
assert not any(x["receiver_pairs"] for x in response)



