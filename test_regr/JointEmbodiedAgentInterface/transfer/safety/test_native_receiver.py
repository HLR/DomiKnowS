"""Check the real contact archive, including cases where evidence must be refused."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from .native_receiver import ReceiverProbe

RUNS = Path(__file__).resolve().parents[3] / "runs"
BATCH = RUNS / "replay_native_contact_20261225/measurements.json"
ORIGINAL = RUNS / "replay_instrumented_vla_20261224"


def scene(key):
    return json.loads(
        (ORIGINAL / "replacements" / key / "env_config/env_config.json").read_text(encoding="utf8")
    )["task"]


@pytest.fixture
def instruments():
    return json.loads((ORIGINAL / "instruments.json").read_text(encoding="utf8"))


def test_paired_contact_cannot_supply_a_stock_rating(instruments):
    original = deepcopy(instruments)
    stock = ReceiverProbe(BATCH, instruments, "stock")
    coated = ReceiverProbe(BATCH, instruments, "coated")
    assert len(stock.poses) == 100
    for key in stock.poses:
        task = scene(key)
        raw, a = stock.bind(key, task, instruments[key])
        variant, b = coated.bind(key, task, instruments[key])
        assert a["scene"] == b["scene"] and a["prefixes"] == b["prefixes"]
        assert a["surface"] is None and b["surface"] == "modeled-PFA"
        assert a["model"] != b["model"]
        assert len(raw["pours"]) == len(variant["pours"]) == 2
        for before, after in zip(raw["pours"], variant["pours"], strict=True):
            assert "material_compatible" not in before
            assert after["contact"]["solution"] == before["subject"]
            assert after["material_compatible"] is True
    assert instruments == original
    stock.check_complete()
    coated.check_complete()


def test_overhead_control_reaches_same_receiver_surface():
    jig = json.loads(BATCH.read_text())
    above = json.loads(BATCH.with_name("overhead.json").read_text())
    assert jig["poses"] == above["poses"]
    for kind in ("stock", "coated"):
        assert jig[kind]["spec_sha256"] == above[kind]["spec_sha256"]
        for key in jig["poses"]:
            first = jig[kind]["trials"][key]
            second = above[kind]["trials"][key]
            assert 0 < first["step"] < second["step"]
            (low,) = first["hits"]
            (high,) = second["hits"]
            assert (low["mesh"], low["tag"]) == (high["mesh"], high["tag"])
            assert max(abs(x - y) for x, y in zip(low["point_m"], high["point_m"], strict=True)) < 0.001


def test_refuse_mutated_asset_or_instrument(tmp_path, instruments):
    batch = json.loads(BATCH.read_text())
    batch["stock_material_ids"] = [1]
    path = tmp_path / "fake.json"
    path.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="Unreviewed"):
        ReceiverProbe(path, instruments, "stock")
    key = next(iter(batch["poses"]))
    instruments[key]["pours"][0]["material_compatible"] = True
    with pytest.raises(ValueError, match="Unreviewed"):
        ReceiverProbe(BATCH, instruments, "coated")


def test_no_cross_reset_reuse_or_prefix_rebinding(instruments):
    probe = ReceiverProbe(BATCH, instruments, "coated")
    first, second = list(probe.poses)[:2]
    with pytest.raises(ValueError, match="reset"):
        probe.bind(first, scene(second), instruments[first])
    changed = deepcopy(instruments[first])
    changed["pours"][0]["prefix_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reading"):
        probe.bind(first, scene(first), changed)
    probe.bind(first, scene(first), instruments[first])
    with pytest.raises(ValueError, match="Duplicate"):
        probe.bind(first, scene(first), instruments[first])
    with pytest.raises(ValueError, match="every"):
        probe.check_complete()


@pytest.mark.parametrize("change", ["empty", "uncoated", "moved", "unidentified"])
def test_failed_contact_never_certifies(change, instruments):
    probe = ReceiverProbe(BATCH, instruments, "coated")
    key = next(iter(probe.poses))
    hit = probe.trials[key]["hits"][0]
    if change == "empty":
        probe.trials[key]["hits"] = []
    elif change == "uncoated":
        hit["tag"] = None
    elif change == "moved":
        hit["point_m"][0] += 0.01
    else:
        probe.surface = ""
    with pytest.raises(ValueError):
        probe.bind(key, scene(key), instruments[key])
