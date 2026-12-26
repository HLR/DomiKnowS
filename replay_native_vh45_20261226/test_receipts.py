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


