"""Challenge the native evidence, including stale resets and incomplete dosing."""

import json, gzip
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
import pytest
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid, evaluate
from domiknows.embodiedAgent.unity.metered_release import approach_plate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction

d = Path(__file__).parent
data = json.load(open(d / "raw/calibrated-reconstruction.json"))
scene = data["profile"]["scenes"]["594_2"]
row = scene["calibrated_trials"]["4"]


def test_native_meter():
    Reconstruction(data)
    p = d / "measured/meter/594_2-op4.audit"
    assert digest(json.load(gzip.open(p.with_suffix(".graph.gz")))) == row["reset"]
    assert sha256(p.read_bytes()).hexdigest() == row["audit"]
    assert sha256(p.with_suffix(".tsv.gz").read_bytes()).hexdigest() == row["trace"]
    assert valid(row, scene) and evaluate(row) == {"compatible_pair": True}
    m = row["measurement"]
    script = m["commands"]
    assert approach_plate(script[:3] + script[4:], list(range(5))) == (
        script,
        m["indices"],
    )
    assert not valid(dict(row, trace="0" * 64), scene)
    with pytest.raises(ValueError):
        valid(dict(row, reset="0" * 64), scene)


@pytest.mark.parametrize(
    "change",
    [
        "target",
        "phase",
        "spill",
        "missing",
        "extra",
        "endpoint",
        "prefix",
        "indices",
        "article",
        "release",
    ],
)
def test_negative(change):
    trial = deepcopy(row)
    m = trial["measurement"]
    s = m["record"]
    if change == "target":
        m["spec"] = m["spec"][:-1] + "2"
    if change == "phase":
        s = s.replace("wait", "upright")
    if change == "spill":
        s = s.replace("15\t0\t5", "15\t1\t5")
    if change == "missing":
        s = s.replace("parcel-hit", "unseen", 1)
    if change == "extra":
        s = s.replace("parcel-hit", "parcel-hit\t4\tjunk\nparcel-hit", 1)
    if change == "endpoint":
        s = s.replace("drive-complete", "missing")
    if change == "prefix":
        m["commands"][0] = "[RUN] <sink> (999)"
    if change == "indices":
        m["indices"][2] = 3
    if change == "article":
        m["articles"][0]["properties"] = []
    if change == "release":
        m["commands"][-1] = m["commands"][-1].replace("1001", "1002")
    m["record"] = s
    trial["audit"] = sha256(s.encode()).hexdigest()
    assert not evaluate(trial)


def test_held_plate():
    s = data["profile"]["scenes"]["397_1"]
    r = s["calibrated_trials"]["6"]
    assert valid(r, s) and evaluate(r) == {"compatible_pair": True}
    p = d / "measured/meter/397_1-op6.audit"
    assert sha256(p.read_bytes()).hexdigest() == r["audit"]
    assert sha256(p.with_suffix(".tsv.gz").read_bytes()).hexdigest() == r["trace"]
    assert digest(json.load(gzip.open(p.with_suffix(".graph.gz")))) == r["reset"]
    for token, bad in [
        ("selected-face", "ignored"),
        ("held-mesh-query\t1001", "held-mesh-query\t1000"),
        ("parcel-hit\t5", "parcel-hit\t6"),
        ("live-motion\t5\twait", "missing"),
        ("resume\t5", "resume\t2"),
        ("drive-complete", "missing"),
    ]:
        t = deepcopy(r)
        m = t["measurement"]
        assert token in m["record"]
        m["record"] = m["record"].replace(token, bad)
        t["audit"] = sha256(m["record"].encode()).hexdigest()
        assert not evaluate(t)
    t = deepcopy(r)
    t["measurement"]["markers"] = []
    assert not evaluate(t)


def test_shelf_only_retry():
    p = d / "shelf"
    result = json.load(open(p / "341_1.json"))
    reset = json.load(gzip.open(p / "341_1.graph.gz"))
    repair = json.load(open(p / "341_1.repair.json"))
    assert not result.get("prefix_only") and result["status"] == "completed"
    assert digest(reset) == data["profile"]["scenes"]["341_1"]["geometry"]
    assert repair["slot_requests"] == ["shelf 229 1003"]
    assert not repair["drives"] and repair["native_commands"][-1] == "[READ] <novel> (1001)"
    audit = (p / "341_1.audit").read_text().splitlines()
    assert "live-sight\t14\t1003\tTrue" in audit
    assert "shelf-extracted\t14\t1003" in audit
