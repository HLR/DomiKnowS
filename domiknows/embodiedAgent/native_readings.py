"""Read the original live VLABench model for --vlabench-instruments.

Never reconstruct an omitted mirror permutation or infer fluid quantities from
a tilt. Supply the verified original reset and calibrated sensors from the
instrumented experiment, in the units below. Stock models lack liquid gauges.
"""
from math import isfinite

from .native_assets import component_key
from .simulator import finite_vector, mirror_snapshot


def original_reset(task):
    return component_key(dict(components=task["components"], room=task.get("scene")))


def panel_readings(physics, mirrors, task):
    """Call during export, before the original model and its bindings are discarded."""
    buttons = getattr(mirrors, "option_buttons", None)
    if not buttons:
        return None
    expected = {c["name"] for c in task["components"] if c["class"] == "Button"}
    if set(buttons) != expected or len(buttons) != len(expected):
        raise ValueError("Mirror bindings must cover this panel exactly once")
    saved = [c for c in task["components"] if c.get("class") == "Mirrors"]
    if len(saved) != 1 or not saved[0].get("option_buttons") or not saved[0].get("reflectance"):
        # A newly sampled model cannot supply bindings to a legacy reset.
        return None
    ratios = saved[0]["reflectance"]
    if (list(buttons) != saved[0]["option_buttons"] or not finite_vector(ratios, len(buttons))
            or not all(0 <= v <= 1 for v in ratios)):
        raise ValueError("Mirror observations disagree with the saved configuration")
    bindings = {}
    for i, button in enumerate(buttons):
        body = mirrors.mjcf_model.find("body", f"mirror_{i}")
        material = mirrors.mjcf_model.find("material", f"reflectance_{i}")
        if body is None or material is None:
            return None
        # VLABench assigns the material by name. Other MJCF builders
        # retain a direct element reference until compilation.
        geoms = [g for g in body.find_all("geom")
                 if g.material == material or g.material == material.name]
        if len(geoms) != 1:
            return None
        bindings[button] = geoms[0]
    snapshot = mirror_snapshot(physics, bindings, task["components"])
    if snapshot["reflectance"].keys() != expected:
        return None
    if any(abs(snapshot["reflectance"][name]-v) > 1e-7 for name, v in zip(buttons, ratios)):
        raise ValueError("Live mirror values differ from the original reset")
    # MJCF stores material values as float32. Return the matching serialized
    # values to avoid treating numeric round-off as a conflicting observation.
    return dict(scene_sha256=original_reset(task), modified=False, reflectance=dict(zip(buttons, ratios)))


def sensor_sample(physics, sensors):
    """Sample calibrated MJCF sensor elements at one MuJoCo substep.

    The dose channel measures cumulative delivery by this source. Clearance
    is the minimum stream-to-obstacle distance across the entire stream.
    """
    fields = {"delivered_ml", "fill_ml", "capacity_ml", "clearance_m"}
    if not sensors:
        return None
    if set(sensors) - fields:
        raise ValueError("Unexpected native fluid channel")
    sample = {"time_s": float(physics.data.time)}
    ids = set()
    for name, sensor in sensors.items():
        channel = physics.bind(sensor)
        index = int(channel.element_id)
        if index < 0 or index in ids or len(channel.sensordata) != 1:
            raise ValueError("Expected distinct scalar sensors")
        ids.add(index)
        sample[name] = float(channel.sensordata[0])
    if not all(map(isfinite, sample.values())):
        raise ValueError("Nonfinite native sensor data")
    return sample


def pour_record(task, prefix, source, destination, samples, *, provenance,
                error_ml, clearance_error_m, max_relative_speed_m_s):
    """Summarize a single complete instrumented pour, including its pre-dose sample.

    The caller owns the calibrated error and speed bounds and must sample
    before delivery starts through the end of flow. Chemistry compatibility
    requires a separate independent observation.
    """
    if not samples or all(x is None for x in samples):
        return None
    names = {c["name"] for c in task["components"]}
    bounds = [error_ml, clearance_error_m, max_relative_speed_m_s]
    if (source not in names or destination not in names or source == destination or not provenance.strip()
            or not finite_vector(bounds, 3) or min(bounds) < 0):
        raise ValueError("Missing selected pair or invalid calibration")
    if len(samples) < 2 or any(s is None or s.keys() != samples[0].keys()
                               or not all(map(isfinite, s.values())) for s in samples):
        raise ValueError("Incomplete native trace")
    times = [s["time_s"] for s in samples]
    gaps = [b-a for a,b in zip(times, times[1:])]
    if min(gaps) <= 0:
        raise ValueError("Nonmonotonic sensor trace")
    start = samples[0]
    record = dict(action="pour", operation=len(prefix), prefix_sha256=component_key(prefix),
                  subject=source, destination=destination, source=provenance)
    for channel, field in (("fill_ml", "fill_before_ml"), ("capacity_ml", "capacity_ml")):
        if channel in start:
            if min(s[channel] for s in samples) < 0:
                raise ValueError("Invalid volumetric measurement")
            record[field] = [max(0., start[channel]-error_ml), start[channel]+error_ml]
    if "delivered_ml" in start:
        readings = [s["delivered_ml"] for s in samples]
        if readings[0] < 0 or any(a > b+2*error_ml for a,b in zip(readings, readings[1:])):
            raise ValueError("Cumulative meter reset during pour")
        dose = readings[-1]-readings[0]
        if dose > 2*error_ml:
            record["dose_ml"] = [dose-2*error_ml, dose+2*error_ml]
    if "clearance_m" in start:
        distances = [s["clearance_m"] for s in samples]
        # An interval straddling zero cannot prove collision or clearance.
        if min(distances) > clearance_error_m or min(distances) <= -clearance_error_m:
            record["stream_path"] = dict(samples_m=distances,
                                         maximum_travel_m=max(gaps)*max_relative_speed_m_s+clearance_error_m)
    return record

