"""Reset-bound physical capabilities, never motion or material certificates."""
import math

from domiknows.embodiedAgent.instruments import reset_digest


def capabilities(key, scene, entry):
    if (entry.get("key") != key or entry.get("reset") != reset_digest(scene)
            or entry.get("engine") != "igibson" or entry.get("modified") is not False
            or entry.get("digest") != reset_digest(entry.get("records"))):
        raise ValueError("Unbound iGibson capability observations")
    records = entry["records"]
    if (not records or records[-1].get("done") is not True
            or any(r["key"] != key for r in records)):
        raise ValueError("Incomplete or mixed iGibson capture")
    known = set(records[0]["instances"]).intersection(scene["types"])
    containers, openings = set(), set()
    for r in records:
        if "inside" in r:
            subject, receiver = r["inside"]
            a, b = r["bodies"]
            # A native Inside witness demonstrates a cavity for some object.
            # It does not establish fit, free volume or access for a new load.
            if (subject in known and receiver in known and subject != receiver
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
