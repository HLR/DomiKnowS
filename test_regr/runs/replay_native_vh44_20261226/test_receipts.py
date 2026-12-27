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
data = json.loads((d / "raw/calibrated-reconstruction.json").read_text())
changes = list(csv.DictReader((d / "changes.csv").open()))


def test_profile():
    Reconstruction(data)
    assert len(changes) == 11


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


release = d / "release"
updated = json.loads((release / "calibrated-reconstruction.json").read_text())
scene = updated["profile"]["scenes"]["772_1"]
trials = scene["calibrated_trials"]


def test_complete_native_receipts():
    Reconstruction(updated)
    old = deepcopy(data["profile"])
    prev = old["scenes"]["772_1"]
    assert all(trials[k] == r for k, r in prev["calibrated_trials"].items())
    assert set(trials) - set(prev["calibrated_trials"]) == {"17", "18", "21", "24"}
    old["scenes"]["772_1"] = scene
    assert old == updated["profile"]
    r = trials["17"]
    base = release / "772_1-op17"

    def read(ext):
        return base.with_suffix(ext).read_bytes()

    assert digest(json.loads(gzip.decompress(read(".graph.gz")))) == r["reset"]
    assert sha256(read(".tsv.gz")).hexdigest() == r["trace"]
    assert sha256(read(".audit")).hexdigest() == r["audit"]
    assert (
        "\t".join(r["grasp_trial"]["receipt"]) in read(".audit").decode().splitlines()
    )
    markers = read(".ftaa_script.txt").decode().splitlines()
    assert "16 GRAB 703 752" in markers and "17 PUTBACK 753 799" in markers
    meta = json.loads(read(".json"))
    assert (
        meta["status"] == "completed"
        and meta["prefix_only"]
        and meta["submitted"] == 18
    )
    repair = json.loads(read(".repair.json"))
    assert repair["indices"] == list(range(18)) and not repair["drives"]
    assert meta["proxies"] == scene["replacements"]
    assert meta["proxies"]["1004"] == {"original": "food_egg", "proxy": "lemon"}
    assert repair["native_commands"][-2:] == [
        "[GRAB] <lemon> (1004)",
        "[PUTIN] <lemon> (1004) <freezer> (289)",
    ]
    assert not valid(r, dict(scene, replacements={}))


def test_alternate_grasp_scope():
    # VH44 used reach. Later controllers must not change this receipt's identity.
    r = deepcopy(trials["17"])
    assert r["source"] == "reach"
    assert r["grasp_trial"]["receipt"][0] == "reach-result"
    sources = grasp_sources("putin", "freezer")
    assert sources[0] == r["source"]
    assert "wrist" not in sources
    assert not grasp_sources("putback", "freezer")
    assert not grasp_sources("putin", "dishwasher")
    assert not grasp_sources("putin", "cupboard")
    assert valid(r, scene)
    assert not valid(dict(r, source="leftstep"), scene)
    r["grasp_trial"]["receipt"][1] = "14"
    assert not valid(r, scene)


@pytest.mark.parametrize("i", ["17", "18", "21", "24"])
def test_retention(i):
    row = trials[i]
    m = row["measurement"]
    assert m["settled"] == 9 and m["drift"] <= 0.002 and m["clear"]
    assert evaluate(row)
    for k in ("clear", "retained", "inside"):
        assert not evaluate(dict(row, measurement=dict(m, **{k: False})))
