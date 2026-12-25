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


def trial(p, data, n, row, pair, retained=None):
    _source, receiver = pair
    if receiver not in LINERS:
        return None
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
