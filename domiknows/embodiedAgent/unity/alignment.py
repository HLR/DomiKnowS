"""Fixture calibration and exact restoration on disposable Unity clones."""
from copy import deepcopy
from math import isfinite


def verified_alignment(trace, spec):
    """Require the fixture pivot and every calibrated adjacent collider in the same frame."""
    required = spec.get("alignment")
    if not required or not required.get("neighbors") or not required.get("pivot"):
        return False
    if (trace.get("alignment") != required or trace.get("subject") != spec["subject"]
            or trace.get("part") != spec["part"] or trace.get("mount") != spec["mount"]):
        return False
    if trace.get("action") not in {"open","close"}:
        return False
    target = trace["action"]=="open"
    frames = trace["frames"]
    return bool(frames and frames[-1].get("open") is target
                and all(f.get("part_sampled") is True for f in frames))


def restore_alignment(clone, reference, *, trusted_digest):
    """Use only the original signed-off installation, never a collision-minimizing offset."""
    from .session import digest
    if digest(reference)!=trusted_digest or not reference.get("neighbors"):
        raise ValueError("Missing verified installation")
    if not clone.disposable or clone.scene_sha256 != reference["scene_sha256"]:
        raise ValueError("Wrong alignment clone")
    values = reference["pivot"]
    if len(values)!=3 or not all(isfinite(x) for x in values):
        raise ValueError("Invalid fixture pivot")
    for item in [reference["fixture"],*reference["neighbors"]]:
        if (not item.get("transform") or not item.get("collider_id") or not item.get("asset_id")
                or clone.collider_identity(item["id"])!=(item["asset_id"],item["collider_id"])):
            raise ValueError("Mismatched fixture or neighbor")
    clone.restore_installation(deepcopy(reference))
    if clone.measure_installation()!=reference:
        raise ValueError("Incorrect restored alignment")
    return True
