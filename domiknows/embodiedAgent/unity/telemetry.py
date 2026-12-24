"""Read the legacy player's diagnostic stream without inferring clearance."""
from collections import Counter
import math


def summarize(lines):
    counts, owners, actions, overlaps = Counter(), {}, [], set()
    tick, ended, unassigned = 0, False, set()
    dt = None
    changed = set()
    maximum = 0.
    for raw in lines:
        kind, *args = raw.rstrip("\r\n").split("\t")
        if ended or (dt is None and kind != "start"):
            raise ValueError("Unexpected trace boundary")
        counts[kind] += 1
        if kind == "start":
            if dt is not None:
                raise ValueError("Two episodes in one trace")
            dt = float(args[0])
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("Invalid Unity time step")
        elif kind == "action":
            actions.append([int(args[0]), args[1], tick])
        elif kind in {"inventory","live","material","phase","envelope","failed"}:
            if kind=="envelope" and len(args)!=6:
                raise ValueError("Invalid skin envelope")
        elif kind == "shape":
            if len(args)<6:
                raise ValueError("Incomplete collider geometry")
        elif kind == "part":
            part, owner = map(int, args[:2])
            if part in owners and owners[part] != owner:
                raise ValueError("Changed collider identity")
            owners[part] = owner
            if owner < 0:
                unassigned.add(part)
        elif kind in ("pose", "disabled"):
            part = int(args[0])
            if part not in owners or len(args) != 11 or not all(math.isfinite(float(x)) for x in args[1:]):
                raise ValueError("Invalid collider pose")
            if tick:
                changed.add(part)
        elif kind == "bounds":
            box = list(map(float, args[1:]))
            if (int(args[0]) not in owners or len(box) != 6 or not all(map(math.isfinite, box))
                    or any(a > b for a,b in zip(box, box[3:]))):
                raise ValueError("Invalid collider bounds")
        elif kind == "tick":
            tick += 1
            if int(args[0]) != tick:
                raise ValueError("Missing Unity physics tick")
        elif kind in ("overlap", "shadow", "unmeasured"):
            pair = tuple(sorted(map(int, args[:2])))
            unassigned.update(i for i in pair if i not in owners)
            if kind in ("overlap", "shadow"):
                depth = float(args[2])
                if not math.isfinite(depth) or depth < 0:
                    raise ValueError("Invalid penetration depth")
                overlaps.add(pair)
                maximum = max(maximum, depth)
        elif kind in ("end", "boundary"):
            if int(args[0]) != tick:
                raise ValueError("Invalid boundary tick")
            ended = kind == "end"
        else:
            raise ValueError("Unknown observation type")
    return dict(envelopes=counts["envelope"],skin_errors=counts["failed"],ended=ended, ticks=tick, dt=dt, actions=actions, parts=len(owners),
                disabled_samples=counts["disabled"], shadow_contacts=counts["shadow"],
                bounds=counts["bounds"], unknown_ids=len(unassigned), moving_or_added=len(changed), overlap_pairs=len(overlaps),
                unmeasured=counts["unmeasured"], max_depth_m=maximum, diagnostic_only=True)

