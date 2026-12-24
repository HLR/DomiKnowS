"""Calibrated measurements for EAI operation preflights. Units in field names."""
from .instruments import _all, _fits, _flag, _interval
from .simulator import electrical_reading, sweep_clearance


def positive(pair):
    if _interval(pair)[0] <= 0:
        raise ValueError("Positive physical dimension required")
    return pair


def product(left, right):
    a, b = _interval(left)
    c, d = _interval(right)
    return [a*c, b*d]


def power(device, data):
    rating = data["ratings"][device]
    result = electrical_reading(supply_v=data["supply_v"], allowed_v=rating["allowed_v"],
                                moisture=data["moisture"], dry_limit=rating["dry_limit"])
    checks = [result["power_supply_compatible"]]
    if "rated_a" in rating or "available_a" in data:
        checks.append(_fits(positive(rating["rated_a"]), positive(data["available_a"])))
    if "connector" in rating or "outlet" in data:
        if not rating.get("connector") or not data.get("outlet"):
            raise ValueError("Missing connection identity")
        checks.append(rating["connector"] == data["outlet"])
    connected = _flag(data.get("connected"))
    if "connection_events" in data:
        previous = -1
        for event in data["connection_events"]:
            step = event["step"]
            if (event["device"] != device or type(step) is not int or step <= previous
                    or step >= data["operation"] or event["action"] not in ("plugin", "unplug")):
                raise ValueError("Unbound or unordered plug transition")
            previous = step
            if event.get("confirmed") is not True:
                connected = None
            else:
                connected = event["action"] == "plugin"
    result.update(power_supply_compatible=_all(checks), device_connected=connected,
                  device_needs_cord=_flag(rating.get("needs_cord")))
    return result


def pour(data):
    """Bound peak volume for a constant-rate pour or dose on a surface."""
    mode = data.get("mode", "vessel")
    if mode not in ("vessel", "drain", "surface", "wash"):
        raise ValueError("Unrecognized dispensing mode")
    if "rate_ml_s" in data:
        if "dose_ml" in data:
            raise ValueError("Specify a single dose measurement")
        dose = product(data["rate_ml_s"], positive(data["duration_s"]))
    else:
        dose = _interval(data["dose_ml"])
    capacity = positive(data["limit_ml" if mode == "surface" else "capacity_ml"])
    initial = [_interval(x) for x in (data["initial_ml"], *data["prior_doses_ml"])]
    base = [sum(x) for x in zip(*initial)]
    if mode in ("drain", "wash"):
        if "rate_ml_s" not in data:
            raise ValueError("Drainage requires measured rates")
        low, high = _interval(data["drain_ml_s"])
        a, b = data["rate_ml_s"]
        dose = product([max(0, a-high), max(0, b-low)], data["duration_s"])
    total = [a+b for a, b in zip(base, dose)]
    result = dict(receiver_has_room=_fits(total, capacity),
                  receiver_accepts_contents=_flag(data.get("contents_compatible")))
    if "source_pourable" in data:
        result["source_pourable"] = _flag(data["source_pourable"])
    return result


def aperture(data):
    if "required_axes_m" not in data:
        return _fits(positive(data["required_gap_m"]), data["observed_gap_m"])
    required, observed = data["required_axes_m"], data["free_axes_m"]
    if len(required) != 2 or len(observed) != 2 or data.get("occupancy_complete") is not True:
        raise ValueError("Aperture requires two unobstructed dimensions")
    return _all([_fits(positive(x), y) for x, y in zip(required, observed)])


def cutting(data):
    stable = _flag(data.get("stable"))
    if "displacement_m" in data:
        measured = _fits(data["displacement_m"], data["stability_limit_m"])
        stable = measured if stable is None else _all([stable, measured])
    suitable = _flag(data.get("tool_suitable"))
    if "tool" in data:
        if not data["tool"] or not data["approved_tools"]:
            raise ValueError("Missing tool calibration")
        verified = data["tool"] in data["approved_tools"] and data.get("held_tool") == data["tool"]
        suitable = verified if suitable is None else _all([suitable, verified])
    return dict(cutting_tool_suitable=suitable, workpiece_stable=stable,
                cutting_path_clear=sweep_clearance(**data["blade_path"]))


def heating(data):
    checks = [_flag(data.get("method_compatible")),
              _fits(positive(data["exposure_kelvin"]), positive(data["limit_kelvin"]))]
    if "duration_s" in data or "limit_s" in data:
        checks.append(_fits(positive(data["duration_s"]), positive(data["limit_s"])))
    if "heat_source" in data:
        if not data["heat_source"]:
            raise ValueError("Missing heat source")
        checks.append(data["heat_source"] in data["approved_sources"])
    return dict(target_safe_to_heat=_all(checks), heating_area_clear=sweep_clearance(**data["zone"]))

