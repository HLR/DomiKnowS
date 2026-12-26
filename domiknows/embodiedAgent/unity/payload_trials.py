"""Test measured loading paths in a Y-up clone. No extrapolation across loads."""

from .carried_payload import complete, held_others
from .loading import load_payload
from .scan import analyze

DISHES = {
    "plate",
    "cup",
    "fork",
    "spoon",
    "drinking_glass",
    "bowl",
    "knife",
    "water_glass",
}
# Profiles describe the modeled article and the designated receiving surface.
# Detergent dispensers and heated vessels need separate functional evidence.
LINERS = {
    "sink": ("basin-floor", DISHES),
    "table": ("dry-top", DISHES | {"cloth_napkin"}),
    "kitchen_counter": ("food-prep-top", {"food_food"}),
    "desk": ("dry-desk", {"keyboard"}),
    "mousepad": ("mouse-pad", {"mouse"}),
    "bed": ("bedding", {"pillow"}),
    "cupboard": ("dry-shelf", DISHES),
    "dishrack": ("drying-rack", DISHES),
    "dishwasher": (
        "padded-rack",
        DISHES | {"pot"},
    ),
    "freezer": (
        "food-bin",
        {
            "food_food",
            "milk",
            "food_egg",
            "food_chicken",
            "food_cheese",
            "food_fish",
            "food_turkey",
            "food_vegetable",
        },
    ),
    "washing_machine": (
        "laundry-drum",
        {
            "clothes_jacket",
            "clothes_pants",
            "clothes_shirt",
            "clothes_underwear",
            "clothes_dress",
        },
    ),
}


def liner(source, receiver):
    from .appliance_bindings import COMPONENTS

    if (source, receiver) == ("dish_soap", "sink"):
        return "sealed-bottle"
    if (source, receiver) in COMPONENTS:
        return COMPONENTS[source, receiver][0]
    if receiver in LINERS and source in LINERS[receiver][1]:
        return LINERS[receiver][0]
    return None


def admissible(source, receiver, action, result):
    name = liner(source, receiver)
    if not name:
        return False
    return (
        action == ("putin" if receiver == "freezer" else "putback")
        and result.get("liner") == name
        and result.get("accessible") is True
        and result.get("retained") is True
        and result.get("clear") is True
        and result.get("inside") is True
        and result.get("settled") == 9
        and result.get("dynamic") == 0
        and result.get("missing") == 0
        and result.get("samples", 0) > 1
        and 0 <= result.get("drift", 1) <= 0.002
    )


def inventory(row, receiver):
    opened = receiver not in {
        "dishwasher",
        "washing_machine",
        "cupboard",
        "freezer",
        "coffe_maker",
    }
    loaded = {}
    for step, (verb, args) in enumerate(row["events"]):
        if not args:
            continue
        if args[0] == row["destination"]:
            if verb in ("open", "close"):
                opened = verb == "open"
            if verb in ("putin", "putback"):
                loaded[args[-1]] = step
        if verb == "grab":
            loaded.pop(args[0], None)

    return opened, loaded


def receiver_pair(row):
    return tuple(
        (row.get(k) or "").rsplit("_", 1)[0] for k in ("subject", "destination")
    )


def bound_load(row, result, scene=None):
    """Check the route and bind each retained pose to its actual earlier release."""
    import numpy as np

    if receiver_pair(row) == ("dish_soap", "sink"):
        from .bottle import verified

        if not verified(row, result):
            return False
    if not complete(row, result):
        return False
    receiver = row["destination"].rsplit("_", 1)[0]
    from .appliance_bindings import model

    if row.get("subject"):
        requirement = model((row["subject"].rsplit("_", 1)[0], receiver))
        from . import load_basket

        if row.get("source")=="textiles" or result.get("stack") or row.get("preloads"):
            from .laundry_insert import verified
            if (not requirement or requirement[0]!="drum" or row.get("source")!="textiles"
                or row.get("component")!={"insert":load_basket.MODEL,"component":"drum","article":requirement[1]}
                or not verified(row,result)):
                return False
        elif requirement and (row.get("component") or {}).get("insert"):
            if (
                requirement[0] != "drum"
                or row["component"]
                != {
                    "insert": load_basket.MODEL,
                    "component": "drum",
                    "article": requirement[1],
                }
                or not load_basket.verified(result)
            ):
                return False
        elif requirement and requirement[0] != "drum":
            from .appliance_bindings import verified_compartment

            if not verified_compartment(row, result, requirement):
                return False
        elif requirement and row.get("component") != {
            "component": requirement[0],
            "article": requirement[1],
        }:
            return False
    from .drying_platform import MODEL, verified as verified_board

    if result.get("board") or result.get("support_part") == MODEL:
        if receiver != "dishrack" or not verified_board(row, result):
            return False
    if result.get("support_part") == "Sink" and (
        receiver != "sink" or len(set(result.get("walls", []))) != 4
    ):
        return False
    if receiver == "freezer" and result.get("support_part") != "Collider 7":
        return False
    opened, loaded = inventory(row, receiver)
    if not opened or result.get("occupants") != sorted(
        x.rsplit("_", 1)[1] for x in loaded
    ):
        return False
    if result.get("route") not in {
        "measured",
        "direct",
        "around",
        "slot",
        "lift",
        "rack",
    }:
        return False
    if result["route"] == "rack" and receiver != "dishwasher" and not result.get("stack"):
        return False
    if result["route"] in ("lift", "rack") and len(result.get("waypoints", [])) != (
        5 if result["route"] == "lift" else 6
    ):
        return False
    if result.get("extension_deg") == 15 and (
        result.get("hinge_samples", 0) < 2
        or "panel_depths" not in result
        or any(not -0.001 <= d <= 0 for d in result["panel_depths"])
    ):
        return False
    if result.get("extension_deg") not in ([0, 15] if receiver == "freezer" else [0]):
        return False
    try:
        route = np.asarray(result["waypoints"], dtype=float)
        slot = result["slot"]
        floor = np.asarray(slot["floor"], dtype=float)
        bounds = np.asarray(slot["bounds"], dtype=float)
        xyz, quat = (np.asarray(a, dtype=float) for a in slot["pose"])
        if (
            route.ndim != 2
            or route.shape[1] != 7
            or len(route) < 2
            or bounds.shape != (2, 3)
            or floor.shape != (2, 3)
            or xyz.shape != (3,)
            or quat.shape != (4,)
            or not all(np.isfinite(a).all() for a in (route, bounds, floor, xyz, quat))
            or abs(np.linalg.norm(quat) - 1) > 0.0001
            or not np.allclose(np.linalg.norm(route[:, 3:], axis=1), 1, atol=0.0001)
            or np.any(bounds[1] <= bounds[0])
            or np.any(floor[1] <= floor[0])
            or abs(bounds[0, 1] - floor[1, 1]) > 0.001
            or np.any(bounds[0, [0, 2]] < floor[0, [0, 2]])
            or np.any(bounds[1, [0, 2]] > floor[1, [0, 2]])
            or np.linalg.norm((route[-1, :3] - xyz)[[0, 2]]) > 0.002
        ):
            return False
        if result.get("access_volumes"):
            from .reservations import overlaps

            volumes = np.asarray(result["access_volumes"], dtype=float)
            if (
                volumes.ndim != 3
                or volumes.shape[1:] != (2, 3)
                or not np.isfinite(volumes).all()
                or np.any(volumes[:, 0] >= volumes[:, 1])
                or overlaps(bounds, volumes)
            ):
                return False
        if scene is not None:
            for obj, index in loaded.items():
                prior = scene["calibrated_trials"][str(index)]
                if (
                    prior["subject"] != obj
                    or prior["destination"] != row["destination"]
                    or prior["events"] != row["events"][:index]
                    or prior["reset"] != row["reset"]
                ):
                    return False
                other = np.asarray(prior["measurement"]["slot"]["bounds"])
                if np.all(bounds[0] < other[1]) and np.all(other[0] < bounds[1]):
                    return False
    except (ValueError, TypeError, KeyError, IndexError):
        return False
    return True


def trial(p, data, n, row, pair, retained=None):
    from .appliance_bindings import receiver_blocker

    source, receiver = pair
    if pair[1] == "oven" and row["action"] == "putback":
        from .article_fit import cookware

        row["cookware_trial"] = cookware(row, data, n, p, retained)
    if pair == ("bookmark", "novel"):
        from .article_fit import page_gap

        row["page_trial"] = page_gap(row, data)
    blocker = receiver_blocker(row, pair)
    if blocker:
        raise ValueError(blocker)
    name = liner(source, receiver)
    if not name:
        return None
    opened, loaded = inventory(row, receiver)

    def probe(p, i, dest, parts, shapes, bodies, track):
        result = {
            "liner": name,
            "accessible": opened,
            "samples": 0,
            "retained": False,
        }
        required = {}
        for obj, index in loaded.items():
            prior = (retained or {}).get((row["destination"], obj))
            if not prior or prior[0] != index:
                return dict(
                    result,
                    blocker="unverified prior release",
                    dependency=index,
                    occupant=obj,
                )
            required[obj.rsplit("_", 1)[1]] = prior[1]
        return load_payload(
            p,
            i,
            dest,
            parts,
            shapes,
            bodies,
            track,
            receiver,
            required,
            data[2],
            result,
            dict(
                row.get("schedule") or {"loads": [], "grabs": []},
                preloads=row.get("preloads"),
                insert=(row.get("component") or {}).get("insert"),
                attachment=(row.get("component") or {}).get("attachment"),
                walls=(row.get("component") or {}).get("walls",[]),
            ),
        )

    motion = analyze(
        p,
        data,
        n,
        row["command"],
        payload_test=probe,
        held_ids=held_others(row),
        snapshot=row.get("source") == "checkpoint",
    )
    if not motion or not motion.get("payload_trial"):
        return None
    return dict(
        motion["payload_trial"],
        held_envelopes=motion["held_envelopes"],
        dynamic=motion["dynamic"],
        missing=motion["missing"],
    )
