"""Match trace components to their declared function in the calibrated profile."""

import math
import re

# The inventory contains a dishwasher shell for access experiments, not a
# laundry receptacle. A coffee pot and an appliance lid are distinct parts.
COMPONENTS = {
    ("coffee_filter", "coffe_maker"): ("filterbasket", "coffeefilter"),
    ("ground_coffee", "coffe_maker"): ("filterbasket", "groundcoffee"),
    ("dish_soap", "dishwasher"): ("detergentdispenser", "dishwasherdetergent"),
    ("laundry_detergent", "washing_machine"): ("detergentdrawer", "laundrydetergent"),
    ("soap", "washing_machine"): ("detergentdrawer", "laundrysoap"),
}


def model(pair):
    if pair[1] == "washing_machine" and pair[0].startswith("clothes_"):
        return "drum", pair[0].replace("_", "")
    return COMPONENTS.get(pair)


def matches(name, token):
    # Strip model suffix numbers, but never accept a substring such as
    # "dishwashingliquid" for a dishwasher-specific detergent.
    return re.sub(r"[^a-z]", "", name.lower()) == token


def component_evidence(pair, subject, destination, data):
    requirement = model(pair)
    if not requirement:
        return None
    parts, shapes, _ = data

    def names(owner):
        return sorted(
            {
                name
                for j, part in parts.items()
                if part[0] == owner
                and part[4] == "False"
                and j in shapes
                and shapes[j][4] != "empty"
                for name in (shapes[j][1], part[2])
            }
        )

    components = names(destination)
    articles = names(subject)
    part, article = requirement
    if not any(matches(x, part) for x in components):
        raise ValueError("Missing functional component: " + part)
    if not any(matches(x, article) for x in articles):
        raise ValueError("Unverified article material: " + article)
    return {"component": part, "article": article}


def observed_stance(audit, n, action):
    marker = f"stance-observed\t{n}\t{action}\t"
    rows = [
        line[len(marker) :] for line in audit.splitlines() if line.startswith(marker)
    ]
    if len(rows) != 1:
        return None
    try:
        return [
            [float(v) for v in group.strip("()").split(",")]
            for group in rows[0].split("\t")
        ]
    except ValueError:
        return None


def valid_stance(stance):
    if (
        not isinstance(stance, list)
        or len(stance) != 3
        or any(
            not isinstance(p, list)
            or len(p) != 3
            or not all(type(v) in (float, int) and math.isfinite(v) for v in p)
            for p in stance
        )
    ):
        return False
    hips, left, right = stance
    return (
        all(0 < hips[1] - foot[1] < 1.5 for foot in (left, right))
        and 0 < math.dist(left, right) < 1.6
    )
