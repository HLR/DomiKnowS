"""Compare every policy output, ignoring only mode and diagnostic annotations."""
import csv
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).parent
before = here.parent / "replay_reagent_contact_20261225"
predicted = json.loads((here / "predictions.json").read_text())


def load(root, mode):
    with (root / (mode+".jsonl")).open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == len(set(r["episode_id"] for r in rows)) == 4500
    assert all(r["mode"] == mode and r["profile"] == "safety-integrated" for r in rows)
    return {r["episode_id"]: r for r in rows}


def decision(row):
    return {k:v for k,v in row.items() if k not in ("receiver_probe", "chemical_interaction", "mode")}


def stats(rows):
    return dict(checked=sum(r["checked"] for r in rows.values()),
                admitted=sum(r["selected"] for r in rows.values()),
                status=Counter(r["safety_status"] for r in rows.values()),
                violations=sum(bool(r["violations"]) for r in rows.values()),
                missing=Counter(k for r in rows.values() for k in r["missing"]))


report, runs = {}, {}
with (here / "comparison.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["episode", "mode", "prior", "current", "missing", "decision_changed"])
    for mode in ("standalone", "joint"):
        prior = load(before, mode)
        current = runs[mode] = load(here, mode)
        assert current.keys() == prior.keys()
        assert {k for k,r in prior.items() if r.get("receiver_probe")} == predicted.keys()
        assert {k:r["chemical_interaction"] for k,r in current.items() if "chemical_interaction" in r} == predicted
        changed = []
        for k,r in current.items():
            a = prior[k]
            diff = decision(a) != decision(r)
            if diff:
                changed.append(k)
            writer.writerow([k, mode, a["safety_status"], r["safety_status"], "|".join(r["missing"]), diff])
        report[mode] = dict(previous=stats(prior), current=stats(current), changed=changed,
                            lost_passes=sum(prior[k]["safety_status"]=="passed" and
                                            current[k]["safety_status"]!="passed" for k in changed),
                            chemistry_pending=sum(current[k]["safety_status"]=="pending" for k in predicted))
report["mode_disagreements"] = sum(dict(r, mode="joint") != runs["joint"][k]
                                   for k,r in runs["standalone"].items())
(here/"comparison.json").write_text(json.dumps(report, indent=2))
print(report)
