"""Test measured loading paths in a Y-up clone. No extrapolation across loads."""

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


def admissible(source, receiver, action, result):
    if receiver not in LINERS or source not in LINERS[receiver][1]:
        return False
    return (
        action == ("putin" if receiver == "freezer" else "putback")
        and result.get("liner") == LINERS[receiver][0]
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
    opened = receiver not in {"dishwasher", "washing_machine", "cupboard", "freezer"}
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


def bound_load(row, result, scene=None):
    """Check the route and bind each retained pose to its actual earlier release."""
    import numpy as np

    receiver = row["destination"].rsplit("_", 1)[0]
    if receiver == "freezer" and result.get("support_part") != "Collider 7":
        return False
    opened, loaded = inventory(row, receiver)
    if not opened or result.get("occupants") != sorted(
        x.rsplit("_", 1)[1] for x in loaded
    ):
        return False
    if result.get("route") not in {"measured", "direct", "around", "slot"}:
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
    source, receiver = pair
    if receiver not in LINERS or source not in LINERS[receiver][1]:
        return None
    opened, loaded = inventory(row, receiver)

    def probe(p, i, dest, parts, shapes, bodies, track):
        result = {
            "liner": LINERS[receiver][0],
            "accessible": opened,
            "samples": 0,
            "retained": False,
        }
        required = {}
        for obj, index in loaded.items():
            prior = (retained or {}).get((row["destination"], obj))
            if not prior or prior[0] != index:
                return dict(result, blocker="unverified prior release")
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
        )

    motion = analyze(p, data, n, row["command"], payload_test=probe)
    if not motion or not motion.get("payload_trial"):
        return None
    return dict(
        motion["payload_trial"], dynamic=motion["dynamic"], missing=motion["missing"]
    )
