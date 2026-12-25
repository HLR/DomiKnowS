"""Reset-bound physical capabilities, never motion or material certificates."""
import math

from domiknows.embodiedAgent.instruments import reset_digest
from ..protocol import digest


def fixed_mouth(reading):
    """A rigid receiver with no lid mechanism and a measured open cavity.

    The aperture is not a fit certificate for any particular object.
    """
    w = reading.get("witness")
    if (not w or len(reading["bodies"]) != 1 or reading["constraints"] != []
            or reading["opening_joints"] != 0 or any(j != 4 for j in reading["joints"])):
        return False
    body = reading["bodies"][0]
    lo, hi = reading["box"]
    point = w["point"]
    if len(point) != 3 or not all(a < b < c for a, b, c in zip(lo, point, hi)):
        return False
    if len(w["down"]) != 9 or len(w["side"]) != 32:
        return False
    axis = w.get("axis", [0, 0, 1])
    u, v = w.get("basis", [[1, 0, 0], [0, 1, 0]])
    directions = (u, v, axis)
    if any(len(d) != 3 for d in directions):
        return False
    for i, a in enumerate(directions):
        for j, b in enumerate(directions):
            if not math.isclose(sum(x*y for x, y in zip(a, b)), float(i == j), abs_tol=1e-6):
                return False
    for i, (hit, xyz, normal) in enumerate(w["down"]):
        angle = (i - 1) * math.pi / 4
        x, y = (0, 0) if not i else (.006 * math.cos(angle), .006 * math.sin(angle))
        delta = [xyz[j] - point[j] for j in range(3)]
        dx, dy, depth = (sum(a*b for a, b in zip(delta, d)) for d in directions)
        if (hit != body or not .45 <= normal <= 1.00001
                or not math.isclose(dx, x, abs_tol=1e-5)
                or not math.isclose(dy, y, abs_tol=1e-5)
                or not -math.dist(lo, hi) <= depth <= -.01199
                or not all(a <= b <= c for a, b, c in zip(lo, xyz, hi))):
            return False
    return all(hit == body and .008 <= distance <= math.dist(lo, hi)
               for hit, distance in w["side"])


def physical_grip(record, entities):
    """Verify one selected friction grasp, scoped to an exact planning prefix."""
    action, subject = record["action"], record["subject"]
    prefix = record["prefix"]
    if (action not in ("left_grasp", "right_grasp") or subject not in entities
            or any(t not in entities for _, t in prefix)
            or len(record["wrist"]) != 3 or not all(map(math.isfinite, record["wrist"]))
            or len(record["rotation"]) != 4 or not math.isclose(math.hypot(*record["rotation"]), 1., abs_tol=1e-6)
            or any(not (math.isfinite(q) and 0 < force <= .5 and 0 < speed <= 1)
                   for _, q, force, speed in record["motors"])
            or record["initial_gap"] <= 0 or not math.isfinite(record["initial_gap"])
            or not math.isclose(record["dt"], 1/240)
            or len(record["ticks"]) != 600
            or [m[0] for m in record["motors"]] != list(range(1, 11))):
        raise ValueError("Unbound physical grasp trial")
    for i, (tick, displacement, links, other, external, attached) in enumerate(record["ticks"]):
        if (tick != i or external != [] or attached is not False
                or len(displacement) != 3 or not all(math.isfinite(x) for x in displacement)):
            raise ValueError("Incomplete or obstructed grasp")
        if i >= 480 and (other != [] or displacement[2] < .04
                         or len(set(links).intersection(range(1, 11))) < 2):
            raise ValueError("No sustained unassisted hold")
    return len(prefix), digest([[op, [target]] for op, target in prefix]), action, subject


def slicer_tools(scene, entry, entities):
    """Read native Slicer states from an already validated reset catalog."""
    records = entry["records"]
    known = set(records[0]["instances"]).intersection(scene["types"], entities)
    tools = set()
    for row in records:
        if row.get("sensor") != "slicer":
            continue
        bodies = row.get("bodies")
        if (row.get("name") in known and row.get("capability") == "Slicer"
                and isinstance(bodies, list) and bodies
                and all(type(b) is int and b >= 0 for b in bodies)
                and len(set(bodies)) == len(bodies)):
            tools.add(row["name"])
    return tools


def capabilities(key, scene, entry):
    if (entry.get("key") != key or entry.get("reset") != reset_digest(scene)
            or entry.get("engine") != "igibson" or entry.get("modified") is not False
            or entry.get("digest") != reset_digest(entry.get("records"))):
        raise ValueError("Unbound iGibson capability observations")
    records = entry["records"]
    if (not records or records[-1].get("done") is not True
            or any(r["key"] != key for r in records)):
        raise ValueError("Incomplete or mixed iGibson capture")
    instances = set(records[0]["instances"])
    known = instances.intersection(scene["types"])
    # Slicing activates a different collision body. Only accept the exact
    # child linked by the reset's native ObjectMultiplexer and matching IDs.
    parts = {}
    for r in records:
        if r.get("sensor") != "multiplexer":
            continue
        part = r["part"]
        parent, marker, index = part.rpartition("_part_")
        if (part not in instances or not marker or not index.isdigit()
                or parent not in known or r["parents"] != [parent]
                or part in parts or not r["bodies"]):
            raise ValueError("Unbound iGibson piece")
        parts[part] = r["bodies"]
    containers, openings = set(), set()
    for r in records:
        if "inside" in r:
            subject, receiver = r["inside"]
            a, b = r["bodies"]
            # A native Inside witness demonstrates a cavity for some object.
            # It does not establish fit, free volume or access for a new load.
            if ((subject in known or parts.get(subject) == a)
                    and receiver in known and subject != receiver
                    and a and b and set(a).isdisjoint(b)
                    and all(type(i) is int and i >= 0 for i in a + b)):
                containers.add(receiver)
        if r.get("articulation") in known and type(r.get("opened")) is bool:
            for joint, kind, low, high, q in r["joints"]:
                if (type(joint) is int and joint >= 0 and kind in (0, 1)
                        and all(math.isfinite(x) for x in (low, high, q))
                        and low < high and low - 1e-3 <= q <= high + 1e-3):
                    openings.add(r["articulation"])
    return containers, openings
