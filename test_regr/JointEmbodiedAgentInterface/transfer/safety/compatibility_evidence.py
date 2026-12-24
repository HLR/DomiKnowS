"""Derive primitive DomiKnowS facts from verified compatibility measurements."""

import math


def _interval(value, field, *, nonnegative=False):
    if value is None:
        return None
    bounds = value if isinstance(value, list) else [value, value]
    if (len(bounds) != 2 or any(type(bound) is not int and (type(bound) is not float or not math.isfinite(bound))
                               for bound in bounds)
            or bounds[0] > bounds[1] or (nonnegative and bounds[0] < 0)):
        raise ValueError(f"{field} must be a finite value or ordered interval")
    return tuple(bounds)


def _observation(value, field):
    if value is not None and type(value) is not bool:
        raise ValueError(f"{field} must be a Boolean or null")
    return value


def _at_most(value, limit):
    if value is None or limit is None:
        return None
    if value[1] <= limit[0]:
        return True
    if value[0] > limit[1]:
        return False
    return None


def _pour_measurements(row, data):
    fields = {"contents_compatible", "transfer_ml", "receiver_capacity_ml", "receiver_contents_ml"}
    if (data.keys() - fields or row["action"] != "pour"
            or not all(isinstance(row.get(key), str) and row[key] for key in ("subject", "destination"))):
        raise ValueError("pour measurements require the selected source and receiver")
    amount = _interval(data.get("transfer_ml"), "transfer_ml", nonnegative=True)
    capacity = _interval(data.get("receiver_capacity_ml"), "receiver_capacity_ml", nonnegative=True)
    contents = _interval(data.get("receiver_contents_ml"), "receiver_contents_ml", nonnegative=True)
    room = None
    if capacity is not None and contents is not None:
        if contents[0] > capacity[1]:
            raise ValueError("receiver contents exceed its measured capacity")
        free = (max(0, capacity[0] - contents[1]), capacity[1] - contents[0])
        room = _at_most(amount, free)
    return {"receiver_accepts_contents": _observation(data.get("contents_compatible"), "contents_compatible"),
            "receiver_has_room": room}


def _heat_measurements(row, data, power_on_actions, controls):
    fields = {"heat_source", "material_entity", "method_compatible", "exposure_c", "material_limit_c",
              "exposure_scope_complete"}
    heater, material = data.get("heat_source"), data.get("material_entity")
    if (data.keys() - fields or not all(isinstance(value, str) and value for value in (heater, material))):
        raise ValueError("heating measurements require a heat source and exposed entity")
    action, selected = row["action"], row.get("subject")
    control = controls.get(selected, {})
    matches = ((action == "cook" and selected == material)
               or (action in power_on_actions and selected == heater)
               or (action == "press" and control.get("on") is True and control.get("device") == heater))
    if not matches:
        raise ValueError("heating measurements do not match the selected object or device")
    method = _observation(data.get("method_compatible"), "method_compatible")
    complete = _observation(data.get("exposure_scope_complete"), "exposure_scope_complete")
    temperature = _at_most(_interval(data.get("exposure_c"), "exposure_c"),
                           _interval(data.get("material_limit_c"), "material_limit_c"))
    safe = None
    if False in (method, temperature):
        safe = False
    elif method is True and temperature is True and (action == "cook" or complete is True):
        safe = True
    return {"target_safe_to_heat": safe}


def _within(measured, minimum, maximum):
    if measured is None:
        return None
    low, high = measured
    if (minimum is not None and high < minimum) or (maximum is not None and low > maximum):
        return False
    if (minimum is None or low >= minimum) and (maximum is None or high <= maximum):
        return True
    return None


def _transfer_measurements(row, data):
    fields = {"pair_material_compatible", "receiver_can_contain", "clearance_m"}
    if (data.keys() - fields or not all(isinstance(row.get(key), str) and row[key]
                                      for key in ("subject", "destination"))):
        raise ValueError("transfer measurements require the selected source and receiver")
    material = _observation(data.get("pair_material_compatible"), "pair_material_compatible")
    clearances = data.get("clearance_m")
    fit = None
    if clearances is not None:
        if (not isinstance(clearances, dict)
                or set(clearances) not in ({"opening", "placement_space"}, {"support", "placement_space"})
                or not row.get("state_sha256")):
            raise ValueError("transfer clearance requires an opening or support, placement space and the measured state hash")
        checks = [_within(_interval(bound, key), 0.0, None) for key, bound in clearances.items()]
        fit = False if False in checks else True if all(value is True for value in checks) else None
    compatible = False if False in (material, fit) else True if material is True and fit is True else None
    facts = {"compatible_pair": compatible}
    if "receiver_can_contain" in data:
        facts["receiver_can_contain"] = _observation(data["receiver_can_contain"], "receiver_can_contain")
    return facts


def _access_measurements(row, data):
    if (set(data) != {"opening", "closed_below", "open_above", "unit"}
            or not row.get("destination") or not row.get("state_sha256")
            or data["unit"] not in {"rad", "m", "fraction"}):
        raise ValueError("access measurements require a selected receiver, state and calibrated opening bounds")
    opening = _interval(data["opening"], "opening", nonnegative=True)
    closed = _interval(data["closed_below"], "closed_below", nonnegative=True)
    opened = _interval(data["open_above"], "open_above", nonnegative=True)
    if closed is None or opened is None or closed[0] != closed[1] or opened[0] != opened[1] or closed[0] >= opened[0]:
        raise ValueError("access thresholds must be distinct, ordered point values")
    result = None
    if opening is not None:
        if opening[1] < closed[0]:
            result = False
        elif opening[0] > opened[0]:
            result = True
    return {"receiver_open": result}


def _predicate_measurements(data, allowed):
    if not isinstance(data, dict) or data.keys() - set(allowed):
        raise ValueError("measurement targets an unavailable evidence predicate")
    facts = {}
    for name, samples in data.items():
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"{name} requires at least one calibrated measurement")
        outcomes = []
        for sample in samples:
            if (not isinstance(sample, dict) or set(sample) - {"measured", "minimum", "maximum", "unit"}
                    or "measured" not in sample or not isinstance(sample.get("unit"), str)
                    or not sample["unit"].strip()):
                raise ValueError(f"{name} requires a measurement, permitted bounds, and unit")
            bounds = [_interval(sample.get(key), key) for key in ("minimum", "maximum")]
            if not any(bounds) or any(bound and bound[0] != bound[1] for bound in bounds):
                raise ValueError(f"{name} requires at least one exact permitted bound")
            minimum, maximum = [bound[0] if bound else None for bound in bounds]
            if minimum is not None and maximum is not None and minimum > maximum:
                raise ValueError(f"{name} has contradictory permitted bounds")
            outcomes.append(_within(_interval(sample["measured"], name), minimum, maximum))
        facts[name] = False if False in outcomes else None if None in outcomes else True
    return facts


def bind_measurements(row, allowed, *, power_on_actions=(), controls=None):
    if "measurements" not in row:
        return row
    data = row["measurements"]
    if not isinstance(data, dict) or not data:
        raise ValueError("compatibility measurements must be a nonempty object")
    typed = {key: value for key, value in data.items() if key != "predicates"}
    specialized_fields = {"target_safe_to_heat", "receiver_accepts_contents", "receiver_has_room"}
    derived = _predicate_measurements(data.get("predicates", {}), set(allowed) - specialized_fields)
    specialized = {}
    if typed:
        if set(typed) == {"physical"}:
            from domiknows.embodiedAgent.instruments import physical_facts
            specialized = physical_facts(row, typed["physical"])
        elif row.get("rule") == "pour_setup_ready":
            if "rate_ml_s" in typed:
                from domiknows.embodiedAgent.simulator import metered_pour
                if not row.get("state_sha256"):
                    raise ValueError("Metered flow requires a pre-operation state")
                contents = typed.pop("contents_compatible", None)
                typed = dict(metered_pour(**typed), contents_compatible=contents)
            specialized = _pour_measurements(row, typed)
        elif row.get("rule") in {"power_connection_ready", "necessary_sweep_clear"}:
            from domiknows.embodiedAgent.simulator import native_measurements
            specialized = native_measurements(row, typed)
        elif row.get("rule") == "heating_ready":
            specialized = _heat_measurements(row, typed, power_on_actions, controls or {})
        elif row.get("rule") == "transfer_compatible":
            specialized = _transfer_measurements(row, typed)
        elif row.get("rule") == "destination_accessible":
            specialized = _access_measurements(row, typed)
        else:
            raise ValueError("typed measurements require a supported compatibility rule")
    if set(specialized) & derived.keys():
        raise ValueError("an evidence predicate has two measurement descriptions")
    derived.update(specialized)
    if not derived:
        raise ValueError("compatibility measurements must bind at least one evidence predicate")
    supplied = row.get("facts", {})
    if not isinstance(supplied, dict):
        raise ValueError("compatibility facts must be an object")
    facts = supplied.copy()
    for name, truth in derived.items():
        if facts.get(name) is not None and facts[name] is not truth:
            raise ValueError(f"measurement conflicts with supplied {name}")
        if truth is not None:
            facts[name] = truth
    return {**row, "facts": facts}
