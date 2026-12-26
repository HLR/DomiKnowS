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


def compartment(pair, subject, destination, data, reset=None):
    """Bind the article and physical walls to the same receiver, never its shell."""
    requirement = model(pair)
    if not requirement or requirement[0] == "drum":
        return None
    parts, shapes, samples = data
    component, article = requirement
    active = {
        j
        for j, part in parts.items()
        if j in shapes
        and part[4] == "False"
        and shapes[j][4] != "empty"
        and samples.get(j)
    }

    def owned(owner, token):
        return sorted(
            j
            for j in active
            if parts[j][0] == owner
            and any(matches(x, token) for x in (parts[j][2], shapes[j][1]))
        )

    pieces = owned(destination, component)
    # Only an explicitly mounted component may supply a separate set of
    # floor/ceiling colliders. INSIDE also covers loose items and is insufficient.
    attachment = None
    if not pieces and reset:
        nodes = {str(n["id"]): n for n in reset["nodes"]}
        children = [
            str(e["from_id"])
            for e in reset["edges"]
            if str(e["to_id"]) == destination
            and e["relation_type"] in ("PART_OF", "ATTACHED_TO")
            and matches(
                nodes.get(str(e["from_id"]), {}).get("class_name", ""), component
            )
        ]
        if len(children) == 1 and children[0] not in (subject, destination):
            child = children[0]
            parents = [
                str(e["to_id"])
                for e in reset["edges"]
                if str(e["from_id"]) == child
                and e["relation_type"] in ("PART_OF", "ATTACHED_TO")
            ]
            if parents == [destination]:
                pieces = owned(child, component)
                if pieces and all(
                    all(s[2] == "pose" and s[3] == samples[j][0][3] for s in samples[j])
                    for j in pieces
                ):
                    attachment = child
                else:
                    pieces = []
    articles = owned(subject, article)
    missing = []
    if not pieces:
        missing.append("Missing functional component: " + component)
    if not articles:
        missing.append("Unverified article material: " + article)
    if missing:
        raise ValueError("; ".join(missing))
    walls = [j for j in pieces if shapes[j][4] == "box"]
    if len(walls) < 2:
        raise ValueError("Missing compartment floor or upper boundary")
    return {
        "component": component,
        "article": article,
        "receiver": destination,
        "subject": subject,
        **({"attachment": attachment} if attachment else {}),
        "walls": walls,
        "payload": articles,
    }


def verified_compartment(row, result, requirement):
    proof = row.get("component") or {}
    walls = proof.get("walls", [])
    payload = proof.get("payload", [])
    return (
        proof.get("component") == requirement[0]
        and proof.get("article") == requirement[1]
        and proof.get("receiver") == row["destination"].rsplit("_", 1)[1]
        and proof.get("subject") == row["subject"].rsplit("_", 1)[1]
        and (
            not proof.get("attachment")
            or (
                proof["attachment"] not in (proof["receiver"], proof["subject"])
                and proof["attachment"] == result.get("attachment")
            )
        )
        and len(set(walls)) >= 2
        and bool(payload)
        and set(payload).isdisjoint(walls)
        and result.get("support_id") in walls
        and result.get("payload_id") in payload
        and result.get("ceiling_id") in walls
        and result["ceiling_id"] != result["support_id"]
        and 0.001 <= result.get("ceiling_gap", 0) <= 1.0
    )


def receiver_blocker(row, pair):
    """Resolve placement semantics before treating a receiver as a support."""
    from .carried_payload import held_others

    if pair[1] == "oven":
        # PUTBACK targets the exterior even when the oven door is open.
        # A door observation cannot certify the hot surface or the cookware.
        if row.get("action") == "putback":
            return "Missing verified oven-top support and cookware compatibility"
        edges = [
            verb
            for verb, args in row["events"]
            if verb in ("open", "close") and args == [row["destination"]]
        ]
        if not edges or edges[-1] != "open":
            return "Closed or unverified oven access"
    if pair == ("dish_soap", "plate"):
        return "Soap application requires measured dosing, not bottle placement"
    if pair == ("bookmark", "novel"):
        if row["destination"].rsplit("_", 1)[1] in held_others(row):
            return "Missing synchronized second-hand insertion and page clearance"
        return "Missing measured page aperture"
    return None
