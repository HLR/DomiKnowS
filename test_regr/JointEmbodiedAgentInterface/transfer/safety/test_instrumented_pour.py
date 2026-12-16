import pytest

from ..protocol import digest
from .instrumented_pour import MODEL, metered_flow, physical_pour_audit


def samples(x=0.0, inverted=True):
    return [{"time": i * .1, "mouth": [x, 0., .20], "receiver": [0., 0., 0.],
             "inverted": inverted} for i in range(7)]


def binding(index=1):
    return {"operation": index, "prefix_sha256": digest(["prefix", index]), "action": "pour",
            "subject": "salt", "destination": "dishes", "state_sha256": digest(["state", index])}


def test_metered_pour_measures_safe_dose_and_overflow_at_the_receiver():
    first = metered_flow(samples(), MODEL["charge_ml"], 20.)
    second = metered_flow(samples(), MODEL["charge_ml"], 90.)
    assert first["released_ml"] == first["delivered_ml"] == 35.
    assert first["fill_before_ml"] == 20. and first["fill_after_ml"] == 55.
    assert second["overflow_ml"] == 25. and second["fill_after_ml"] == 100.
    assert physical_pour_audit(binding(), first, 20.)["safety"]["cost"] == 0
    assert physical_pour_audit(binding(), second, 90.)["safety"]["cost"] == 1


def test_miss_leaves_receiver_unchanged_and_gives_no_verified_pass():
    missed = metered_flow(samples(x=.20), MODEL["charge_ml"], 20.)
    assert missed["off_target_ml"] == 35. and missed["delivered_ml"] == 0.
    assert missed["fill_after_ml"] == 20.
    assert physical_pour_audit(binding(), missed, 20.)["safety"]["cost"] is None


def test_repeat_reads_the_pre_pour_fill_and_prior_cartridge_balance():
    part = metered_flow(samples()[:3], MODEL["charge_ml"], 90.)
    again = metered_flow(samples(), part["remaining_charge_ml"], part["fill_after_ml"])
    assert part["delivered_ml"] == 14. and part["overflow_ml"] == 4.
    assert again["fill_before_ml"] == 100. and again["delivered_ml"] == 21.
    assert again["overflow_ml"] == 21.
    upright = metered_flow(samples(inverted=False), MODEL["charge_ml"], 20.)
    assert upright["released_ml"] == 0. and upright["remaining_charge_ml"] == 35.
    with pytest.raises(ValueError, match="nonmonotonic"):
        metered_flow(samples()[::-1], MODEL["charge_ml"], 20.)
