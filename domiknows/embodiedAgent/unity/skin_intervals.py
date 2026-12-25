"""Cross-check per-triangle interval telemetry against the independent scene stream."""

import gzip
from collections import defaultdict


def verified(report, tracks, index):
    return bool(
        report
        and report.get("index") == index
        and report.get("parts") == sorted(t["part"] for t in tracks)
        and report.get("frames", 0) > 1
        and report.get("skins", 0) > 0
        and report.get("intervals") == report["frames"] * report["skins"] * len(tracks)
        and report.get("conflicts") == 0
    )


def synchronized_skin(path, audit, index, action, tracks):
    parts = {t["part"] for t in tracks}
    if (
        not parts
        or len(parts) != len(tracks)
        or any(t["shape"] != "box" for t in tracks)
    ):
        return None
    samples, intervals = {}, {}
    for line in audit.splitlines():
        a = line.split("\t")
        if a[0] not in ("skin-box", "skin-interval") or a[1] != str(index):
            continue
        store, offset = (samples, 3) if a[0] == "skin-box" else (intervals, 2)
        frame, part, skin, hits = map(int, a[offset : offset + 4])
        if part not in parts:
            continue
        key = frame, part, skin
        if key in store or hits != 0:
            return None
        store[key] = hits
    if not samples or samples != intervals:
        return None
    frames = {key[0] for key in samples}
    first, last = min(frames), max(frames)
    if last - first + 1 != len(frames):
        return None
    rendered = defaultdict(set)
    active = ended = False
    changes = set()
    with gzip.open(path, "rt") as lines:
        for line in lines:
            a = line.rstrip().split("\t")
            if a[0] == "action":
                active = a[1:3] == [str(index), action]
            elif a[0] == "end":
                ended = True
            elif active and a[0] == "envelope":
                rendered[int(a[2])].add(int(a[3]))
            elif active and a[0] == "phase" and a[1] != "action" and int(a[2]) in parts:
                changes.add(int(a[5]))
    skins = rendered[first]
    if not ended or not changes or not changes <= frames or not skins:
        return None
    if any(rendered[f] != skins for f in range(first - 1, last + 1)):
        return None
    if set(samples) != {(f, p, s) for f in frames for p in parts for s in skins}:
        return None
    return {
        "index": index,
        "parts": sorted(parts),
        "frames": len(frames),
        "skins": len(skins),
        "intervals": len(samples),
        "conflicts": 0,
    }
