"""Mass-balance checks for an instrumented calibrated appliance.

These tests supplement the normal trace, physical compartment and placement
requirements. A material name or a delivery command never supplies a reading.
"""

import json
import math
from hashlib import sha256

from .appliance_bindings import COMPONENTS


def balanced(samples, capacity, tolerance):
    """Samples are [fixed tick, source g, captured g, spilled g]."""
    if not isinstance(samples, list) or len(samples) < 3:
        return False
    if not all(
        type(v) in (float, int) and math.isfinite(v) and v > 0
        for v in (capacity, tolerance)
    ):
        return False
    previous = None
    for sample in samples:
        if (
            not isinstance(sample, list)
            or len(sample) != 4
            or type(sample[0]) is not int
            or sample[0] < 0
            or not all(
                type(x) in (float, int) and math.isfinite(x) and x >= 0
                for x in sample[1:]
            )
        ):
            return False
        frame, source, recovered, spill = sample
        if spill or recovered > capacity:
            return False
        if previous is None:
            total = source
            if recovered != 0:
                return False
        elif (
            frame != previous[0] + 1 or source > previous[1] or recovered < previous[2]
        ):
            return False
        if abs(source + recovered - total) > tolerance:
            return False
        previous = sample
    return (
        recovered > 2 * tolerance
        and total - source > 2 * tolerance
        and samples[-1][1:] == samples[-2][1:]
    )


def required(pair):
    return pair in COMPONENTS and pair[0] != "coffee_filter"


def verified(row, pair):
    if not required(pair):
        return True
    assay = row.get("assay")
    if not isinstance(assay, dict):
        return False
    component, grade = COMPONENTS[pair]
    return (
        assay.get("component") == component
        and assay.get("grade") == grade
        and assay.get("product") == row["subject"]
        and assay.get("receiver") == row["destination"]
        and assay.get("index") == row["index"]
        and assay.get("reset") == row["reset"]
        and assay.get("trace") == row["trace"]
        and assay.get("audit") == row["audit"]
        and assay.get("walls") == (row.get("component") or {}).get("walls")
        and len(set(assay.get("walls") or [])) >= 2
        and balanced(
            assay.get("samples"), assay.get("capacity_g"), assay.get("resolution_g")
        )
    )


def bind(row, pair, raw, native):
    if not required(pair):
        return
    if native is None or sha256(raw).hexdigest() != row["audit"]:
        raise ValueError("Missing native delivery recording")
    prefix = f"appliance-mass\t{native}\t"
    lines = [
        line[len(prefix) :]
        for line in raw.decode().splitlines()
        if line.startswith(prefix)
    ]
    if len(lines) != 1:
        raise ValueError("Missing unique appliance mass recording")
    measurement = json.loads(lines[0])
    if not isinstance(measurement, dict) or type(measurement.get("index")) is not int:
        raise ValueError("Invalid appliance measurement")
    row["assay"] = dict(measurement, audit=row["audit"], trace=row["trace"])
    if not verified(row, pair):
        raise ValueError("Unbound or incomplete appliance delivery")
