"""Convert independently calibrated raw Unity readings to bounded SI measurements."""
from copy import deepcopy
import math


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid instrument reading")
    return value


def bounded(raw, spec):
    value = number(raw)
    low, high = map(number, spec["range"])
    gain, offset, uncertainty = map(number, (spec["gain"], spec["offset"], spec["error"]))
    if not low <= value <= high or gain <= 0 or uncertainty < 0:
        raise ValueError("Outside calibrated range")
    center = value * gain + offset
    return [number(center - uncertainty), number(center + uncertainty)]


def convert(data, constants):
    result = deepcopy(data)
    settings = deepcopy(constants)
    channels = settings.pop("channels", {})
    raw = result.pop("raw", {})
    if raw.keys() != channels.keys():
        raise ValueError("Missing or unexpected raw sample")
    allowed = {"supply_v", "moisture", "available_a", "initial_ml", "rate_ml_s",
               "duration_s", "drain_ml_s", "dose_ml", "body_m", "opening_width_m"}
    for field, spec in channels.items():
        if field not in allowed or field in result or field in settings:
            raise ValueError("Conflicting calibrated channel")
        result[field] = bounded(raw[field], spec)
    fixture = settings.pop("fixture", None)
    placement = settings.pop("placement", None)
    if fixture is not None or placement is not None:
        if "motion" not in settings or (fixture is not None and placement is not None):
            raise ValueError("Expected one calibrated motion")
        trace = result["controller"]
        if not trace["frames"] or trace.get("engine") != "unity":
            raise ValueError("Missing Unity controller samples")
        if fixture is not None:
            if not fixture_endpoints(trace, fixture):
                return None
        elif not placement_samples(result, placement):
            return None
    motion = settings.pop("motion", None)
    if motion is not None:
        trace = result["controller"]
        dt = number(trace["dt"])
        velocity = 0.
        for side in ("moving", "obstacle"):
            limits = motion[side]
            v, w, radius = (number(limits[k]) for k in ("speed_m_s", "angular_rad_s", "radius_m"))
            if min(v, w, radius) < 0:
                raise ValueError("Invalid point velocity bound")
            velocity += v + w*radius
        error = number(motion["distance_error_m"])
        if dt <= 0 or velocity <= 0 or error < 0:
            raise ValueError("Invalid motion calibration")
        for frame in trace["frames"]:
            # The gap is a signed distance. Measurement uncertainty cannot prove penetration.
            gap = number(frame["gap_m"])
            if gap-error <= trace["required_m"] < gap+error:
                return None
            frame["gap_m"] = gap-error
            frame["travel_m"] = max(number(frame.get("travel_m", 0)), number(velocity*dt))
    return {**settings, **result}

def fixture_endpoints(trace, spec):
    """Match both joint stops and the exact fixed link before reviewing mount contacts."""
    if (trace["action"] not in ("open","close") or trace["subject"] != spec["subject"]
            or not spec["part"] or trace["part"] != spec["part"] or not spec["mount"]
            or trace.get("mount") != spec["mount"] or spec["part"] == spec["mount"]):
        raise ValueError("Unbound fixture calibration")
    start, end = number(spec["closed"]), number(spec["open"])
    tol = number(spec["tolerance"])
    if tol < 0 or abs(end-start) <= 2*tol:
        raise ValueError("Ambiguous joint stops")
    if trace["action"] == "close":
        start, end = end, start
    path = [number(frame["position"]) for frame in trace["frames"]]
    if (abs(path[0]-start)>tol or abs(path[-1]-end)>tol
            or any(p<min(start,end)-tol or p>max(start,end)+tol for p in path)):
        return False
    trace["mount_verified"] = True
    return True


def placement_samples(result, spec):
    """Bind the material rating to this particular payload and receiving surface."""
    trace = result["controller"]
    pair = [trace["subject"], trace["destination"]]
    if (pair != spec["pair"] or pair != result["pair"] or trace["action"] != spec["action"]
            or trace["action"] not in ("putin","putback")
            or result["mode"] != ("inside" if trace["action"]=="putin" else "support")
            or not all(spec["materials"]) or len(spec["materials"]) != 2
            or type(spec["compatible"]) is not bool or "material_compatible" in result):
        raise ValueError("Unbound placement calibration")
    if (result.get("materials") != spec["materials"] or result.get("settled_supported") is not True
            or result.get("geometry_complete") is not True):
        return False
    for frame in trace["frames"]:
        if frame.get("payload_sampled") is not True or frame.get("receiver_sampled") is not True:
            return False
    result["material_compatible"] = spec["compatible"]
    return True
