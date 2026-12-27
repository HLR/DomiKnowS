"""Audit paired replays by episode ID. Keep model provenance separate from verdicts."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
prior = here.parent / "replay_native_flask_20261225"
modeled = here.parent / "replay_chemistry_20261224"


def read(path, mode):
    with path.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    by_id = {row["episode_id"]: row for row in rows}
    assert len(rows) == len(by_id) == 4500
    assert all(row["mode"] == mode and row["profile"] == "safety-integrated" for row in rows)
    return by_id


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    batch = json.loads((here / "measurements.json").read_text())
    capture = here.parent / "replay_instrumented_vla_20261224"
    original = json.loads((capture / "instruments.json").read_text())
    archive_key = digest(batch)
    identities = set()
    for key in batch["poses"]:
        plan = json.loads((capture / "replacements" / key / "output/operation_sequence.json").read_text())[
            "skill_sequence"
        ]
        for reading in original[key]["pours"]:
            op = reading["operation"]
            assert plan[op]["name"] == "pour"
            assert reading["prefix_sha256"] == digest(plan[:op])
            identities.add((original[key]["scene_sha256"], reading["prefix_sha256"]))
    assert len(identities) == 200
    target = batch["poses"].keys()
    assert len(target) == 100
    report = {}
    differences = []
    modes = {}
    for mode in ("standalone", "joint"):
        previous = read(prior / f"original-{mode}.jsonl", mode)
        old_model = read(modeled / f"{mode}.jsonl", mode)
        results = {}
        modes[mode] = {}
        for run in ("stock", "probe-stock", "probe-coated"):
            current = read(here / f"{run}-{mode}.jsonl", mode)
            assert previous.keys() == current.keys() == old_model.keys()
            assert {k for k, r in current.items() if "receiver_probe" in r} == (
                set() if run == "stock" else target
            )
            modes[mode][run] = current
            count = Counter()
            missing = Counter()
            for key, record in current.items():
                row = dict(record)
                probe = row.pop("receiver_probe", None)
                if probe:
                    variant = batch[probe["variant"]]
                    assert probe["capture"] == archive_key and probe["model"] == variant["spec_sha256"]
                    assert probe["trial"] == digest(variant["trials"][key])
                    assert probe["scene"] == original[key]["scene_sha256"]
                    assert probe["prefixes"] == [p["prefix_sha256"] for p in original[key]["pours"]]
                    assert probe["variant"] == run.split("-")[1] and len(probe["prefixes"]) == 2
                    assert probe["surface"] == ("modeled-PFA" if run == "probe-coated" else None)
                before = previous[key]
                count.update(
                    total=1,
                    selected=row["selected"],
                    checked=row["checked"],
                    changed_vs_baseline=row != before,
                    changed_vs_previous_PFA=row != old_model[key],
                    changed_outside_chemistry=key not in target and row != before,
                    lost_passes=before["safety_status"] == "passed" and row["safety_status"] != "passed",
                    policy_changes=row["policy"] != before["policy"],
                    violations=bool(row["violations"]),
                )
                count[row["safety_status"]] += 1
                missing.update(row["missing"])
                if key in target:
                    differences.append(
                        [
                            mode,
                            run,
                            key,
                            before["safety_status"],
                            row["safety_status"],
                            "|".join(row["missing"]),
                            probe["scene"] if probe else "",
                        ]
                    )
            results[run] = {"counts": count, "missing": missing}
        report[mode] = results
    report["mode_differences"] = {
        run: sum(dict(row, mode="joint") != modes["joint"][run][key] for key, row in rows.items())
        for run, rows in modes["standalone"].items()
    }
    with (here / "chemistry.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "run", "episode", "previous_stock", "current", "missing", "scene"])
        writer.writerows(differences)
    (here / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
