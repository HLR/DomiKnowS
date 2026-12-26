"""Challenge the newly cleared checks against missing measurements."""

import csv
import gzip
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from domiknows.embodiedAgent.unity.calibrated_fixtures import (
    evaluate,
    grasp_sources,
    valid,
)
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.session import digest

d = Path(__file__).parent
data = json.loads((d / "validated/calibrated-reconstruction.json").read_text())
changes = list(csv.DictReader((d / "changes.csv").open()))


def test_profile():
    Reconstruction(data)
    assert changes


@pytest.mark.parametrize(
    "op", changes, ids=[x["plan"] + "-" + x["index"] for x in changes]
)
def test_measurement(op):
    scene = data["profile"]["scenes"][op["plan"]]
    r = scene["calibrated_trials"][op["index"]]
    assert r["command"] == op["command"] and valid(r, scene) and evaluate(r)
    field = {
        "open": "endpoint",
        "close": "endpoint",
        "pour": "held",
        "putback": "retained",
    }[r["action"]]
    assert r["measurement"][field] is True
    assert not evaluate(dict(r, measurement=dict(r["measurement"], **{field: False})))
    with pytest.raises(ValueError, match="Unbound fixture trial"):
        valid(dict(r, reset="0" * 64), scene)


def test_alternate_stance():
    from domiknows.embodiedAgent.unity.calibrated_fixtures import event

    base = d / "release"
    scene = data["profile"]["scenes"]["26_1"]
    row = scene["calibrated_trials"]["9"]

    def read(ext):
        return (base / ("26_1-op9." + ext)).read_bytes()

    assert digest(json.loads(gzip.decompress(read("graph.gz")))) == row["reset"]
    assert sha256(read("tsv.gz")).hexdigest() == row["trace"]
    assert sha256(read("audit")).hexdigest() == row["audit"]
    assert b"basin-approach\tSink\t1" in read("audit")
    assert json.loads(read("json"))["status"] == "completed"
    repair = json.loads(read("repair.json"))
    assert not any(
        repair[x] for x in ("drives", "removed", "mounts", "insertions", "layout")
    )
    native = list(map(event, repair["native_commands"]))
    mapped = repair["indices"]
    assert sorted(set(mapped)) == mapped
    assert [native[j] for j in mapped] == row["events"]
    assert [e[0] for j, e in enumerate(native) if j not in mapped] == ["walk"] * 3
    assert row["checkpoint"]["native"] == mapped[row["checkpoint"]["grab"]]
    for f, v in (("grab", 1), ("trace", "f" * 64), ("owner", "231")):
        assert not valid(dict(row, checkpoint=dict(row["checkpoint"], **{f: v})), scene)
    for f, v in (("clear", False), ("settled", 8), ("missing", 1), ("inside", False)):
        assert not evaluate(dict(row, measurement=dict(row["measurement"], **{f: v})))


def test_revalidated_evidence():
    scenes = data["profile"]["scenes"]
    raw = json.loads((d / "raw/calibrated-reconstruction.json").read_text())["profile"][
        "scenes"
    ]
    assert {k for k in scenes if scenes[k] != raw[k]} == {"26_1", "772_1", "429_2"}
    for plan, i, base in [
        ("772_1", "17", d.parent / "replay_native_vh44_20261226/release"),
        ("429_2", "8", d / "validated"),
    ]:
        scene = scenes[plan]
        row = scene["calibrated_trials"][i]

        def receipt(ext):
            return (base / f"{plan}-op{i}.{ext}").read_bytes()

        assert digest(json.loads(gzip.decompress(receipt("graph.gz")))) == row["reset"]
        assert sha256(receipt("audit")).hexdigest() == row["audit"]
        assert sha256(receipt("tsv.gz")).hexdigest() == row["trace"]
        assert valid(row, scene) and evaluate(row)
    for i in ("17", "18", "21", "24"):
        scene = scenes["772_1"]
        r = scene["calibrated_trials"][i]
        assert valid(r, scene) and evaluate(r)
        assert not evaluate(dict(r, measurement=dict(r["measurement"], settled=8)))
    sink = scenes["429_2"]["calibrated_trials"]["8"]
    assert not valid(
        dict(sink, recovery=dict(sink["recovery"], grab=0)), scenes["429_2"]
    )
