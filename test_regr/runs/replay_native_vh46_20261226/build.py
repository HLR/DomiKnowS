import json, gzip, sys
from hashlib import sha256
from pathlib import Path

d = Path(__file__).resolve().parent
sys.path.insert(0, str(d.parent))
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid, evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction

old = d.parent / "replay_native_vh45_20261226"
data = json.load(open(old / "validated/calibrated-reconstruction.json"))
Reconstruction(data)
scripts = json.load(open(d / "raw/scripts13.json"))
for path in (d / "measured/meter").glob("*.audit"):

    def raw(ext):
        return path.with_suffix(ext).read_bytes()

    result = json.loads(raw(".json"))
    plan = result["key"]
    i = result["submitted"] - 1
    assert (
        path.stem == f"{plan}-op{i}"
        and result["status"] == "completed"
        and result["prefix_only"]
    )
    scene = data["profile"]["scenes"][plan]
    reset = json.loads(gzip.decompress(raw(".graph.gz")))
    assert digest(reset) == scene["geometry"]
    repair = json.loads(raw(".repair.json"))
    assert not any(
        repair[x]
        for x in ("removed", "layout", "insertions", "mounts", "slot_requests")
    )
    assert repair["drives"] == [repair["metered_release"]]
    (r,) = [
        r
        for r in map(json.loads, (old / "raw/trial-results.jsonl").open())
        if r["plan"] == plan and r["index"] == i and r["rule"] == "transfer_compatible"
    ]
    assert (
        r["reset"] == scene["geometry"]
        and r["command"] == scripts[plan][i]
        and not r.pop("passed")
    )
    r.pop("reason", None)
    from domiknows.embodiedAgent.unity.meter_trials import candidate

    r = candidate(d / "measured", r, scene)
    assert r is not None, plan
    scene.setdefault("meter", {})[str(i)] = [r["trace"], r["audit"]]
    assert valid(r, scene) and evaluate(r)
    scene.setdefault("calibrated_trials", {})[str(i)] = r
    print(plan, i, r["command"], r["audit"])
data["sha256"] = digest(data["profile"])
Reconstruction(data)
(d / "raw/calibrated-reconstruction.json").write_text(json.dumps(data))
