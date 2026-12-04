"""Compare two source REINFORCE runs that share a frozen safety profile."""

import argparse
from pathlib import Path

from ..protocol import freeze, read
from .audit import rollout_audit, summarize


def _settings(folder):
    settings = read(folder / "settings.json")
    profile = settings["planner_safety"].copy()
    weight = profile.pop("weight")
    return {**settings, "planner_safety": profile}, weight


def _rows(folder, stage):
    return {
        "eai": read(folder / stage / "eai.json"),
        "vlabench": read(folder / stage / "native" / "scores.json"),
    }


def _identity(rows):
    return [(row["episode_id"], row["input_hash"]) for row in rows]


def _baseline_identity(rows):
    return {domain: [(row["episode_id"], row["input_hash"], row["labels"], row["success"], rollout_audit(row))
                     for row in data] for domain, data in rows.items()}


def _score(rows):
    records = [{**row, "safety": rollout_audit(row)} for row in rows]
    successes = sum(row["success"] for row in records)
    return {"task_successes": successes, "task_success_rate": successes / len(records), **summarize(records)}


def compare(control, treatment):
    control_settings, control_weight = _settings(control)
    treatment_settings, treatment_weight = _settings(treatment)
    if (control_settings != treatment_settings or control_settings.get("optimizer_mode") != "reinforce"
            or control_weight != 0 or treatment_weight <= 0
            or read(control / "schedule.json") != read(treatment / "schedule.json")):
        raise ValueError("safety comparison requires matching REINFORCE settings and schedule, with zero and positive weights")
    control_baseline = _rows(control, "baseline")
    if _baseline_identity(control_baseline) != _baseline_identity(_rows(treatment, "baseline")):
        raise ValueError("frozen checkpoint baseline did not reproduce across safety arms")
    before, after = _rows(control, "final"), _rows(treatment, "final")
    result = {"control_weight": control_weight, "treatment_weight": treatment_weight, "domains": {}}
    for domain, control_rows in before.items():
        treatment_rows = after[domain]
        if not control_rows or _identity(control_rows) != _identity(treatment_rows):
            raise ValueError(f"unmatched {domain} validation inputs")
        base, candidate = _score(control_rows), _score(treatment_rows)
        changes = {name: candidate[name] - base[name] for name in
                   ("task_success_rate", "violation_rate", "unknown_rate", "guard_interventions")}
        result["domains"][domain] = {"baseline": _score(control_baseline[domain]), "control": base,
                                     "treatment": candidate, "treatment_minus_control": changes}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--treatment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.output, compare(args.control, args.treatment))


if __name__ == "__main__":
    main()
