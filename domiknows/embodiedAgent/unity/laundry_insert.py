"""Calibrated removable laundry insert over a measured stack of garments."""

import numpy as np

MODEL = "supported-laundry-insert-v1"


def measure_stack(p, dest, parts, shapes, bodies, fixed, expected):
    from .load_basket import TRAY

    trays = [
        b[0]
        for j, b in bodies.items()
        if parts[j][0] == str(dest) and shapes[j][1] == TRAY and b[3] == "box"
    ]
    floors = []
    for handle in trays:
        lo, hi = np.asarray(p.getAABB(handle))
        if hi[1] - lo[1] < 0.02 and min((hi - lo)[[0, 2]]) > 0.72:
            floors.append((handle, lo, hi))
    if len(trays) != 5 or len(floors) != 1:
        raise ValueError("Incomplete tray geometry")
    mount, lo, hi = floors[0]
    stack = []
    for owner in expected:
        candidates = [
            (j, b) for j, b in bodies.items() if parts[j][0] == owner and b[0] in fixed
        ]
        if len(candidates) != 1 or candidates[0][1][3] != "box":
            raise ValueError("Unbound garment geometry")
        j, (body, *_) = candidates[0]
        if parts[j][1] not in ("clothespants", "clothesshirt"):
            raise ValueError("Unexpected garment proxy")
        low, high = np.asarray(p.getAABB(body))
        stack.append((low[1], owner, low, high))
    top = hi[1]
    left, right = lo, hi
    layers = []
    for _, owner, low, high in sorted(stack):
        if (
            abs(low[1] - top) > 0.001
            or low[1] < top - 0.0001
            or high[1] - low[1] > 0.08
            or np.any(low[[0, 2]] < left[[0, 2]] - 0.0001)
            or np.any(high[[0, 2]] > right[[0, 2]] + 0.0001)
        ):
            raise ValueError("Unsupported or overlapping garment stack")
        layers.append([owner, low.tolist(), high.tolist()])
        left, right, top = low, high, high[1]
    return mount, lo, hi, layers, top


def install(p, dest, parts, shapes, bodies, fixed, expected):
    """Fit a removable shelf with four posts inside the original tray walls."""
    mount, lo, hi, layers, top = measure_stack(
        p, dest, parts, shapes, bodies, fixed, expected
    )
    if not layers or top - hi[1] > 0.15:
        raise ValueError("Insufficient supported insert height")
    center = (lo + hi) / 2
    half = (hi - lo) / 2
    half[[0, 2]] -= 0.04
    half[1] = 0.003
    center[1] = top + 0.007
    handles = []

    def box(at, radii):
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=radii.tolist())
        handle = p.createMultiBody(0, shape, basePosition=at.tolist())
        handles.append(handle)
        return handle

    floor = box(center, half)
    proof = []
    try:
        # Keep every original garment in the collision world. Only the four
        # post contacts may touch the tray floor.
        h = (center[1] - half[1] - hi[1]) / 2
        for x in (-1, 1):
            for z in (-1, 1):
                at = center + np.array(
                    [x * (half[0] - 0.009), 0, z * (half[2] - 0.009)]
                )
                at[1] = hi[1] + h
                post = box(at, np.array([0.007, h, 0.007]))
                for support in [floor, mount]:
                    contacts = p.getClosestPoints(post, support, 0.0001)
                    if not contacts or min(c[8] for c in contacts) < -0.0001:
                        raise ValueError("Unsupported insert post")
                proof.append(at.tolist())
        for handle in handles:
            for obstacle in fixed:
                if obstacle == mount and handle != floor:
                    continue
                if p.getClosestPoints(handle, obstacle, 0.001):
                    raise ValueError("Loaded insert obstructed by " + fixed[obstacle])
    except ValueError:
        for handle in handles:
            p.removeBody(handle)
        raise
    fixed.update({handle: MODEL for handle in handles})
    a, b = np.asarray(p.getAABB(floor))
    return (floor, a, b), {
        "model": MODEL,
        "posts": proof,
        "layers": layers,
        "mount": [lo.tolist(), hi.tolist()],
        "ceiling": float(hi[1] + 0.19),
    }


def verified(row, t):
    proof = t.get("stack") or {}
    if proof.get("model") != MODEL or t.get("support_part") != MODEL:
        return False
    try:
        ids = row["preloads"]
        layers = proof["layers"]
        if (
            not ids
            or sorted(x[0] for x in layers) != sorted(set(ids))
            or len(ids) != len(layers)
        ):
            return False
        lo, hi = np.asarray(proof["mount"], float)
        a, b = np.asarray(t["slot"]["floor"], float)
        posts = np.asarray(proof["posts"], float)
        if posts.shape != (4, 3) or not np.isfinite(posts).all():
            return False
        left, right = lo, hi
        for _, l, u in layers:
            l, u = np.asarray(l), np.asarray(u)
            if (
                not np.isfinite([l, u]).all()
                or np.any(l >= u)
                or u[1] - l[1] > 0.08
                or not -0.0001 <= l[1] - right[1] <= 0.001
                or np.any(l[[0, 2]] < left[[0, 2]] - 0.0001)
                or np.any(u[[0, 2]] > right[[0, 2]] + 0.0001)
            ):
                return False
            left, right = l, u
        expected = [
            [x, (a[1] + hi[1]) / 2, z]
            for x in (a[0] + 0.009, b[0] - 0.009)
            for z in (a[2] + 0.009, b[2] - 0.009)
        ]
        return bool(
            np.allclose(posts, expected, atol=0.0001, rtol=0)
            and np.allclose(a[[0, 2]], lo[[0, 2]] + 0.04, atol=0.0001, rtol=0)
            and np.allclose(b[[0, 2]], hi[[0, 2]] - 0.04, atol=0.0001, rtol=0)
            and abs(a[1] - right[1] - 0.004) < 0.0001
            and abs(b[1] - a[1] - 0.006) < 0.0001
            and t["slot"]["bounds"][1][1] <= hi[1] + 0.19
        )
    except (ValueError, TypeError, KeyError, IndexError):
        return False


def approaches(p, dest, parts, shapes, bodies, init, target, a, b, size):
    """Align the narrow side across the measured door before crossing the rim."""
    panels = [
        np.asarray(p.getAABB(v[0]))
        for j, v in bodies.items()
        if parts[j][0] == str(dest)
        and parts[j][2] == "Collider"
        and shapes[j][1] == "MOD_APP_Dishwasher_door_01"
    ]
    if len(panels) != 1:
        return
    low, high = panels[0]
    door = (low + high) / 2
    axis = max((0, 2), key=lambda j: abs(door[j] - (a[j] + b[j]) / 2))
    sign = 1 if door[axis] > (a[axis] + b[axis]) / 2 else -1
    edge = low[axis] if sign > 0 else high[axis]
    for step in (0.10, 0.055, 0.15):
        interior = target.copy()
        interior[1] += high[1] - step - size[1] / 2 - target[1]
        entry = interior.copy()
        entry[axis] += edge + sign * (size[axis] / 2 + 0.014) - (a[axis] + b[axis]) / 2
        raised = entry.copy()
        raised[1] = max(high[1] + 0.13, init[1])
        turn = raised.copy()
        turn[axis] = init[axis]
        yield [init, turn, raised, entry, interior, target]


def retry(p, root, row, scene, primary, windows, retained):
    """Retry the first garment load on an independently measured reset."""
    import gzip
    import json
    from hashlib import sha256

    from . import load_basket, scan
    from .calibrated_fixtures import evaluate, identities, valid
    from .fixture_slots import same_release
    from .payload_trials import inventory, trial
    from .session import digest

    pair = identities(row)
    i = row["index"]
    if (
        pair[1] != "washing_machine"
        or row["action"] != "putback"
        or inventory(row, pair[1])[1]
    ):
        return None
    samples = [
        x
        for x in scene["probe"]["operations"][str(i)]["sources"]
        if x["source"] == "textiles"
        and x["reset"] == row["reset"]
        and x["native_index"] == i
    ]
    if len(samples) != 1:
        return None
    base = root / "textiles" / (row["plan"] + "-op" + str(i))
    result = json.loads(base.with_suffix(".json").read_text())
    repair = json.loads(base.with_suffix(".repair.json").read_text())
    if (
        result["key"] != row["plan"]
        or result["status"] != "completed"
        or result.get("prefix_only") is not True
        or result["submitted"] != i + 1
        or not repair.get("geometry_search")
        or repair.get("drives")
        or repair["indices"] != list(range(i + 1))
        or repair["native_commands"] != primary["native_commands"][: i + 1]
        or not same_release(
            row["command"],
            repair["native_commands"][i],
            i,
            repair.get("insertions", []),
        )
        or any(repair.get(k) != primary.get(k) for k in ("layout", "mounts", "removed"))
        or len(
            [a for j, v, a, b in windows(base) if j == i and v == "PUTBACK" and a < b]
        )
        != 1
    ):
        return None
    with gzip.open(base.with_suffix(".graph.gz")) as stream:
        reset = json.load(stream)
    audit = base.with_suffix(".audit").read_bytes()
    if (
        digest(reset) != row["reset"]
        or sha256(audit).hexdigest() != samples[0]["audit_sha256"]
    ):
        return None
    subject, receiver = (row[x].rsplit("_", 1)[1] for x in ("subject", "destination"))
    names = {str(n["id"]): n["class_name"] for n in reset["nodes"]}
    inside = sorted(
        str(e["from_id"])
        for e in reset["edges"]
        if str(e["to_id"]) == receiver
        and e["relation_type"] == "INSIDE"
        and names.get(str(e["from_id"])) in ("clothespants", "clothesshirt")
    )
    observed = sorted(
        s.split("\t")[2]
        for s in audit.decode().splitlines()
        if s.startswith("textile-reset\t" + receiver + "\t")
    )
    if (
        observed != inside
        or subject not in inside
        or len(inside) < 2
        or len(set(inside)) != len(inside)
    ):
        return None
    path = base.with_suffix(".tsv.gz")
    data = scan.load(path)
    if not data:
        return None
    preloads = [x for x in inside if x != subject]
    for owner in preloads:
        tracks = [
            data[2][j]
            for j, part in data[0].items()
            if part[0] == owner and part[4] == "False" and data[1][j][4] != "empty"
        ]
        if (
            len(tracks) != 1
            or not tracks[0]
            or any(s[2] != "pose" or s[3] != tracks[0][0][3] for s in tracks[0])
        ):
            return None
    proposed = dict(
        row,
        source="textiles",
        preloads=preloads,
        trace=sha256(path.read_bytes()).hexdigest(),
        audit=samples[0]["audit_sha256"],
        component=load_basket.identify(pair, subject, receiver, data, reset),
    )
    t = trial(p, data, i, proposed, pair, retained)
    proposed["measurement"] = t
    if t and valid(proposed, scene) and evaluate(proposed):
        row.update(proposed)
        return path
    row["textile_blocker"] = (t or {}).get("blocker", "Unverified preloaded transfer")
    return None
