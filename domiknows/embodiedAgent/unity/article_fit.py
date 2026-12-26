"""Operation-scoped measurements for hot supports and two-handed insertion."""

import numpy as np


def oven_surface(client, bodies, parts, dest):
    """Only exterior, level upper faces of the selected oven can carry a pot."""
    faces = []
    for j, (body, pose, _, kind) in bodies.items():
        if parts[j][0] != str(dest) or kind != "box" or "handle" in parts[j][2].lower():
            continue
        a, b = np.array(client.getAABB(body))
        rotation = np.asarray(client.getMatrixFromQuaternion(pose[3:7])).reshape(3, 3)
        if max(abs(rotation[1])) < 0.99999 or min((b - a)[[0, 2]]) < 0.18:
            continue
        faces.append((body, a, b))
    if not faces:
        raise ValueError("No measured horizontal oven support")
    return max(faces, key=lambda item: item[2][1])


def cookware(row, data, native, client, retained):
    from .carried_payload import held_others
    from .loading import load_payload
    from .scan import analyze

    def probe(world, i, dest, parts, shapes, bodies, track):
        if retained and any(k[0] == row["destination"] for k in retained):
            raise ValueError("Occupied oven support")
        return load_payload(
            world,
            i,
            dest,
            parts,
            shapes,
            bodies,
            track,
            "oven",
            {},
            data[2],
            {"liner": "exterior-pot", "accessible": True},
            row.get("schedule"),
        )

    result = analyze(
        client,
        data,
        native,
        row["command"],
        payload_test=probe,
        held_ids=held_others(row),
        snapshot=row.get("source") == "checkpoint",
    )
    if result and result.get("payload_trial"):
        return dict(
            result["payload_trial"],
            dynamic=result["dynamic"],
            missing=result["missing"],
            held_envelopes=result["held_envelopes"],
            diagnostic_only=True,
        )
    return {"blocker": "No measured cookware motion", "diagnostic_only": True}


def page_gap(row, data):
    """Require two distinct measured page faces and the original thin article."""
    parts, shapes, tracks = data
    book = row["destination"].rsplit("_", 1)[1]
    mark = row["subject"].rsplit("_", 1)[1]
    pages = [
        j
        for j, t in parts.items()
        if t[0] == book
        and t[4] == "False"
        and "page" in t[2].lower()
        and shapes[j][4] == "box"
    ]
    strips = [
        j
        for j, t in parts.items()
        if t[0] == mark and t[1] == "bookmark" and t[4] == "False"
    ]
    if len(pages) != 2 or len(strips) != 1:
        raise ValueError("Missing articulated page pair or original bookmark")
    by_frame = []
    for j in [*pages, *strips]:
        by_frame.append(
            {
                f: np.array(tracks.bounds[j, f]).reshape(2, 3)
                for f, _, mode, _ in tracks[j]
                if mode == "pose" and (j, f) in tracks.bounds
            }
        )
    times = sorted(set.intersection(*(set(xs) for xs in by_frame)))
    if len(times) < 3 or times[-1] - times[0] + 1 != len(times):
        raise ValueError("Missing simultaneous page and hand samples")
    gaps = []
    for f in times:
        a, b = sorted([m[f] for m in by_frame[:2]], key=lambda box: box[0, 1])
        strip = by_frame[-1][f]
        margin = b[0, 1] - a[1, 1] - (strip[1, 1] - strip[0, 1])
        if not np.isfinite(margin) or margin < 0.002:
            raise ValueError("Insufficient measured page aperture")
        gaps.append(float(margin))
    return {
        "frames": len(times),
        "minimum_margin_m": min(gaps),
        "diagnostic_only": True,
    }
