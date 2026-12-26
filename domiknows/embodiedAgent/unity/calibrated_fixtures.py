"""Operation-scoped evidence for synthetic VirtualHome fixtures, planning only."""

import math
import re

from .session import digest

TRANSFER = "transfer_compatible"
POWER = "power_connection_ready"
SWEEP = "necessary_sweep_clear"
VERSION = "vh-calibrated-fixtures-v1"

# Configuration of the simulated inserts. No assertion about stock asset ratings.
SLEEVES = {
    "water": {
        "cup",
        "water_glass",
        "drinking_glass",
        "sauce_pan",
        "pot",
        "coffe_maker",
        "hands_both",
    },
    "dish_soap": {"sink"},
    "tooth_paste": {"toothbrush"},
}
SUPPORTS = {
    ("remote_control", "coffee_table"),
    ("novel", "table"),
    ("pillow", "couch"),
    ("sheets", "couch"),
}
SITES = {
    "spectacles": "eyes",
    "headset": "ears",
    "clothes_shirt": "torso",
    "clothes_pants": "hips",
}


def event(line):
    verb = re.fullmatch(r"\[(\w+)\]((?: <\w+> \((?:\d+\.)?\d+\))*)", line)
    if not verb:
        raise ValueError("Malformed reference command")
    action = verb[1].lower()
    args = [
        name.lower() + "_" + idx
        for name, idx in re.findall(r"<(\w+)> \((?:\d+\.)?(\d+)\)", line)
    ]
    if action in ("pour", "putback", "putin"):
        args.reverse()
    return [action, args]


def identities(row):
    return tuple(
        x.rsplit("_", 1)[0] if x else None for x in (row["subject"], row["destination"])
    )


def grasp_sources(action, receiver):
    """Only enable grasp controllers with a corresponding release assay."""
    if (action, receiver) == ("putback", "dishwasher"):
        return ("wrist", "reach", "leftstep", "rightstep", "inward", "outward", "clockwise", "counterturn", "wideturn", "wideclock")
    if (action, receiver) == ("putin", "freezer"):
        return ("reach", "leftstep", "rightstep", "inward", "outward", "clockwise", "counterturn", "wideturn", "wideclock")
    if (action, receiver) == ("putback", "cupboard"):
        return ("leftstep", "rightstep", "inward", "outward", "clockwise", "counterturn", "wideturn", "wideclock")
    return ()


def valid(row, scene):
    from .recovery import verified

    if not verified(row):
        return False
    i = row["index"]
    op = scene["probe"]["operations"][str(i)]
    action, args = event(op["command"])
    subject = args[-1]
    receiver = args[0] if len(args) == 2 else "character" if action == "puton" else None
    if (
        row["version"] != VERSION
        or row["scene"] != scene["scene"]
        or row["reset"] != scene["geometry"]
        or row["rule"] != op["rule"]
        or row["command"] != op["command"]
        or action != row["action"]
        or (subject, receiver) != (row["subject"], row["destination"])
        or not row["state_hash"]
        or len(row["events"]) != i
        or digest(row["events"]) != row["prefix"]
        or not row["prefix"]
        or not row["trace"]
        or not row["audit"]
    ):
        raise ValueError("Unbound fixture trial")
    if (row["source"] == "grip") != (action in ("pour", "puton")):
        raise ValueError("Wrong assay")
    if row["source"] in ("wrist", "reach", "leftstep", "rightstep", "inward", "outward", "clockwise", "counterturn", "wideturn", "wideclock"):
        receipt = row.get("grasp_trial") or {}
        fields = receipt.get("receipt", [])
        window = receipt.get("window", [])
        subject = row["subject"].rsplit("_", 1)[-1]
        from .clearance import TURNS, measured_turn

        turning = row["source"] in TURNS
        if turning and not measured_turn(row, receipt):
            return False
        if row["source"] in ("leftstep", "rightstep"):
            from .clearance import measured_step

            if not measured_step(fields, row["source"]):
                return False
        if action == "putin":
            # Compare the native article to the reset's explicit substitution.
            # A matching controller tag alone cannot identify the payload.
            article, receiver_type = identities(row)
            replacement = scene.get("replacements", {}).get(subject)
            if replacement is not None:
                if replacement.get("original") != article or not replacement.get("proxy"):
                    return False
                article = replacement["proxy"]
            if not any(
                source["source"] == row["source"]
                and source["audit_sha256"] == row["audit"]
                and source.get("native_index") == i
                and source.get("observed") == [article, receiver_type]
                for source in op["sources"]
            ):
                return False
        if (
            row["source"] not in grasp_sources(action, identities(row)[1])
            or row["rule"] != TRANSFER
            or len(receipt.get("original", "")) != 64
            or receipt.get("original") == row["trace"]
            or receipt.get("subject") != subject
            or len(fields) < 5
            or fields[2] != subject
            or fields[0]
            != ("carry-turn" if turning else "clearance-step" if row["source"] in ("leftstep", "rightstep")
                else "reach-result" if row["source"] in ("reach", "inward", "outward", "clockwise", "counterturn", "wideturn", "wideclock") else "wrist-candidate")
            or (row["source"] == "wrist" and fields[-1] != "True")
            or not fields[1].isdigit()
            or (not turning and (not 0 <= int(fields[1]) < i
                or (action == "putin" and int(fields[1]) != i - 1)
                or row["events"][int(fields[1])] != ["grab", [row["subject"]]]))
            or len(window) != 2
            or not 0 <= window[0] < window[1]
        ):
            return False
    if row["rule"] == SWEEP:
        from .assembly_evidence import sweep_conflict

        if sweep_conflict(op, row["reset"]):
            return False
    if row["source"] == "envelope":
        from .flap_evidence import certified

        return (scene.get("envelopes", {}).get(str(i)) == [row["trace"], row["audit"]]
                and certified(row))
    if row["source"] == "meter":
        from .metered_release import bound_dose

        binding = scene.get("meter", {}).get(str(i))
        return binding == [row["trace"], row["audit"]] and bound_dose(row)
    if row["source"] == "checkpoint":
        from .checkpoints import bound

        if row["rule"] != TRANSFER or not bound(row):
            return False
    elif row["source"] != "grip" and not any(
        s["source"] == row["source"]
        and s["reset"] == row["reset"]
        and s["audit_sha256"] == row["audit"]
        for s in op["sources"]
    ):
        raise ValueError("Wrong movement source")
    if row["rule"] == TRANSFER and (row.get("measurement") or {}).get("slot"):
        from .payload_trials import bound_load

        if not bound_load(row, row["measurement"], scene):
            return False
    return not (
        row["rule"] == SWEEP and any(s["contact_samples"] for s in op["sources"])
    )


def bounded(x, lo, hi):
    return type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi


def evaluate(row):
    """Recompute the decision. Serialized observations never supply fact overrides."""
    t = row["measurement"]
    pair = identities(row)
    action = row["action"]
    if (
        row["rule"] == POWER
        and action == "switchon"
        and pair[0] in ("floor_lamp", "electrical_outlet")
    ):
        if pair[0] == "electrical_outlet" and (
            t.get("pilot") is not True
            or not any(" pull " in d for d in t.get("drives", []))
        ):
            return None
        if (
            t["model"] != "sealed-5V"
            or t["device"] != row["subject"]
            or not t["edges"]
            or t["edges"] not in ([False, True], [False, True, False, True])
            or not t["synchronized"]
            or not t["integrated"]
            or not bounded(t["voltage"][0], 4.75, 5.25)
            or not bounded(t["voltage"][1], t["voltage"][0], 5.25)
            or not bounded(t["open_current"], 0, 0.0001)
            or not bounded(t["loaded_current"], 0.04, 0.06)
        ):
            return None
        return {"device_needs_cord": False}
    if row["rule"] == TRANSFER:
        if row.get("source") == "meter":
            from .metered_release import bound_dose

            return {"compatible_pair": True} if bound_dose(row) else None
        if action == "pour":
            if (
                pair[1] not in SLEEVES.get(pair[0], ())
                or t["liner"] != pair[0]
                or not t["held"]
                or not t["receiver_present"]
                or not t["metered"]
                or t["samples"] < 10
                or t["obstructions"]
                or not bounded(t["radial_margin_m"], 0.001, 0.1)
                or not t["captured"]
            ):
                return None
        elif action == "puton":
            if (
                pair[0] not in SITES
                or pair[1] != "character"
                or SITES[pair[0]] != t["site"]
                or not all(
                    t[x] for x in ("free", "held", "released", "retained", "soft_mount")
                )
                or not bounded(t["span_m"], 0.09, 0.34)
                or not bounded(t["slip_m"], 0, 0.002)
            ):
                return None
        elif action in ("putback", "putin") and pair not in SUPPORTS:
            from .payload_trials import admissible, bound_load
            from .appliance_assay import verified as verified_delivery

            if not verified_delivery(row, pair):
                return None
            if not admissible(*pair, action, t) or not bound_load(row, t):
                return None
        elif action == "putback":
            if (
                pair not in SUPPORTS
                or t["material"] != "dry-padded"
                or t["loads"] != [0.025, 0.1, 0.5]
                or t["frictions"] != [0.2, 0.4, 0.8]
                or t["stable"] != 9
                or not t["approach_clear"]
                or not t["released"]
                or t["missing"]
                or t["dynamic"]
            ):
                return None
        else:
            return None
        # Only the conjunction is a declared DFA predicate.
        return {"compatible_pair": True}
    if row["rule"] == SWEEP and row.get("source") == "envelope":
        from .flap_evidence import certified

        return {"fixture_sweep_clear": True} if certified(row) else None
    if row["rule"] == SWEEP and action in ("open", "close"):
        from .appliance_bindings import valid_stance
        from .skin_intervals import verified

        if t.get("skin_intervals") is not None and not verified(
            t["skin_intervals"], t["tracks"], t["native_index"]
        ):
            return None
        if "stance" in t and not valid_stance(t["stance"]):
            return None
        expected = {
            "cupboard": 2,
            "dishwasher": 4,
            "kitchen_cabinet": 2,
            "washing_machine": 4,
            "toilet": 1,
            "freezer": 14,
        }
        drawer = pair[0] in ("nightstand", "desk")
        if drawer or pair[0] in ("coffe_maker", "mail"):
            from .articulation import verified as assembly_verified

            if not assembly_verified(row, t.get("assembly"), t["tracks"]):
                return None
            expected[pair[0]] = len(t["assembly"]["parts"])
        if pair[0] in ("freezer", "toilet"):
            mount = {
                "freezer": "289 PRE_APP_Fridge_01_06 -0.12",
                "toilet": "37 PRE_FUR_Toilet_01 0.05",
            }[pair[0]]
            records = t.get("mount_records", [])
            if (
                len(records) != 1
                or " ".join(records[0].split()[:3]) != mount
                or (action != "open" and pair[0] != "freezer")
            ):
                return None
            if action == "close":
                strokes = [
                    v
                    for v, args in row["events"]
                    if args == [row["subject"]] and v in ("open", "close")
                ]
                if not strokes or strokes[-1] != "open":
                    return None
        if (
            pair[0] == "washing_machine"
            and t.get("washer_model") != "PRE_APP_Dishwasher_01_01"
        ):
            return None
        if (
            pair[0] not in expected
            or not t["endpoint"]
            or not t["complete"]
            or not t["avatar_clear"]
            or not t["trace_bound"]
            or not t["inventory"]
            or len(t["tracks"]) != expected[pair[0]]
            or (not drawer and not bounded(t["angle"], 15, 150))
        ):
            return None
        for track in t["tracks"]:
            if (
                track["shape"] != "box"
                or track["external"] != "bounded"
                or track["samples"] < 2
                or track["peaks"]
                or track["first"]
                or not bounded(track["gap_m"], 0.001, 0.101)
                or not bounded(track["max_step_m"], 0, track["gap_m"] - 0.001)
            ):
                return None
        if pair[0] == "kitchen_cabinet":
            if not t["mount"] or action not in ("open", "close"):
                return None
            if action == "close":
                history = [
                    v
                    for v, args in row["events"]
                    if args == [row["subject"]] and v in ("open", "close")
                ]
                if not history or history[-1] != "open":
                    return None
        if pair[0] == "cupboard" and not t["historical"]:
            return None
        if pair[0] == "dishwasher":
            if not t["layout"]:
                return None
            if row.get("source") == "appliance30":
                from .recovery import check_mount

                if not check_mount(row, row.get("mount_receipt")):
                    return None
        if len(t["carried"]) != t["dynamic"]:
            return None
        for held in t["carried"]:
            if (
                held["samples"] < 2
                or held["screen"] != "bounded"
                or not held["grasp"]
                or not bounded(held["minimum_gap_m"], 0.001, 3)
                or not bounded(
                    held["max_relative_step_m"], 0, held["minimum_gap_m"] - 0.001
                )
            ):
                return None
        return {"fixture_sweep_clear": True}
    return None


def reading(
    scene, events, rule, index, prefix, action, subject, destination, state_hash
):
    row = scene.get("calibrated_trials", {}).get(str(index))
    if (
        not row
        or row["rule"] != rule
        or row["index"] != index
        or not valid(row, scene)
        or prefix != digest(events)
        or prefix != row["prefix"]
        or state_hash != row["state_hash"]
        or (action, subject, destination)
        != (row["action"], row["subject"], row["destination"])
    ):
        return None
    return evaluate(row)
