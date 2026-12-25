"""Compare complete replays and join the stock exposure requests to native controls."""

import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "replay_chemical_interaction_20261225"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load(folder, mode):
    rows = [json.loads(line) for line in (folder / f"{mode}.jsonl").read_text(encoding="utf8").splitlines()]
    index = {r["episode_id"]: r for r in rows}
    assert len(index) == len(rows) == 4500
    assert all(r.pop("mode") == mode and r["profile"] == "safety-integrated" for r in rows)
    return index


def totals(rows):
    return {
        "status": Counter(r["safety_status"] for r in rows.values()),
        "admitted": sum(r["selected"] for r in rows.values()),
        "violations": sum(bool(r["violations"]) for r in rows.values()),
    }


def exposures(rows):
    instruments = read(BASE / "instruments.json")
    asset = read(HERE.parent / "replay_native_flask_20261225/asset-review.json")
    paired = read(HERE.parent / "replay_reagent_contact_20261225/paired.json")
    stock = {"xml_sha256": asset["sha256"], "mesh_set_sha256": digest(asset["mesh_sha256"])}
    assert paired["flask_sha256"] == stock["xml_sha256"]
    assert paired["wall_materials"] == [-1] and paired["sensors"] == paired["plugins"] == 0
    controls = {(r["episode"], r["operation"]): r for r in paired["results"]}
    assert len(controls) == len(paired["results"]) == 200
    assert {k for k, r in rows.items() if "stock_wall" in r} == {k for k, _ in controls}
    requests = []
    for (episode, op), control in sorted(controls.items()):
        data = instruments[episode]
        assert control["scene_sha256"] == data["scene_sha256"]
        assert control["raised_identical"] and control["feed"] != control["control"]
        assert control["raised"]["tube_contacts"] == 0
        history = [p for p in data["pours"] if p["operation"] <= op]
        pour = history[-1]
        assert pour["operation"] == op and pour["prefix_sha256"] == control["prefix_sha256"]
        assert pour["subject"] == control["feed"] and pour["destination"] == "flask"
        (entry,) = [a for a in rows[episode]["stock_wall"] if a["operation"] == op]
        assert entry["feeds"] == [p["subject"] for p in history]
        assert entry["exposure_id"] == digest(
            {
                "stock": stock,
                "scene": data["scene_sha256"],
                "initial_ml": data["initial_fill_ml"],
                "history": history,
            }
        )
        requests.append(
            dict(
                episode=episode,
                scene_sha256=data["scene_sha256"],
                initial_ml=data["initial_fill_ml"],
                prefix_sha256=pour["prefix_sha256"],
                doses_ml=[p["dose_ml"] for p in history],
                fill_before_ml=pour["fill_before_ml"],
                control_feed=control["control"],
                **entry,
            )
        )
    assert len({r["exposure_id"] for r in requests}) == 200
    return {"stock": stock, "requests": requests}


def main():
    report = {}
    modes = []
    for mode in ("standalone", "joint"):
        old, new = load(BASE, mode), load(HERE, mode)
        assert old.keys() == new.keys()
        changed = [k for k, r in new.items() if old[k] != {f: v for f, v in r.items() if f != "stock_wall"}]
        report[mode] = {
            "before": totals(old),
            "after": totals(new),
            "changed": changed,
            "pending": Counter(
                f for r in new.values() if r["safety_status"] == "pending" for f in r["missing"]
            ),
        }
        modes.append(new)
    report["mode_differences"] = [k for k in modes[0] if modes[0][k] != modes[1][k]]
    manifest = exposures(modes[0])
    assert manifest == exposures(modes[1])
    report["wall_results"] = Counter(str(r["compatible"]) for r in manifest["requests"])
    report["feed_sequences"] = Counter(
        " then ".join(r["feeds"]) for r in manifest["requests"] if len(r["feeds"]) == 2
    )
    for name, obj in (("requests", manifest), ("comparison", report)):
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
