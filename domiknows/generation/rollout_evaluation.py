"""Compare independently scored rollouts on the same cohort."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

from .rollouts import RolloutCase, RolloutRecord, rollout_index
from .rule_revision.rules import RuleSet


@dataclass(frozen=True)
class PairedRolloutEvaluation:
    baseline: tuple[RolloutRecord, ...]
    candidate: tuple[RolloutRecord, ...]

    def summarize(self) -> dict:
        return compare_rollouts(self.baseline, self.candidate)


def _case_index(cases: Iterable[RolloutCase]) -> dict[str, RolloutCase]:
    indexed = {}
    for case in cases:
        if case.episode_id in indexed:
            raise ValueError(f"duplicate evaluation episode {case.episode_id}")
        indexed[case.episode_id] = case
    if not indexed:
        raise ValueError("paired evaluation requires a nonempty cohort")
    return indexed


def validate_rollout_cohort(cases: Iterable[RolloutCase], records: Iterable[RolloutRecord], *,
                            rule_version: int | None = None) -> tuple[RolloutRecord, ...]:
    """Require exactly the declared cohort, and align results to its order."""
    expected = _case_index(cases)
    observed = rollout_index(records)
    if observed.keys() != expected.keys():
        raise ValueError(f"rollout cohort differs: missing={sorted(expected.keys() - observed.keys())}, "
                         f"unexpected={sorted(observed.keys() - expected.keys())}")
    for key, case in expected.items():
        record = observed[key]
        if record.case != case:
            raise ValueError(f"rollout case differs for {key}: group, seed, or evaluation inputs changed")
        if rule_version is not None and record.rule_version != rule_version:
            raise ValueError(f"rollout {key} used rule version {record.rule_version}, expected {rule_version}")
    return tuple(observed[key] for key in expected)


def evaluate_paired_rollouts(
    cases: Iterable[RolloutCase],
    evaluate: Callable[[tuple[RolloutCase, ...], RuleSet | None], Iterable[RolloutRecord]],
    *,
    baseline_snapshot: RuleSet | None = None,
    candidate_snapshot: RuleSet | None = None,
    evaluate_candidate: Callable[[tuple[RolloutCase, ...], RuleSet | None], Iterable[RolloutRecord]] | None = None,
) -> PairedRolloutEvaluation:
    """Run each arm on the same declared cases with its pinned snapshot.

    Use a separate candidate evaluator to compare model checkpoints or other
    configurations. The adapter owns simulator reset and independent scoring. It receives
    the same ordered cases in both arms, including any revised goal identifier.
    Record missing observations and failed executions as episode outcomes.
    """
    cohort = tuple(_case_index(cases).values())

    def run(evaluator, snapshot):
        version = None if snapshot is None else snapshot.version
        return validate_rollout_cohort(cohort, evaluator(cohort, snapshot), rule_version=version)

    return PairedRolloutEvaluation(run(evaluate, baseline_snapshot),
                                   run(evaluate if evaluate_candidate is None else evaluate_candidate, candidate_snapshot))


def _summarize(pairs):
    summary = {"episodes": len(pairs)}
    for name in ("original_goal_success", "revised_goal_success", "valid"):
        values = [(getattr(before.result, name), getattr(after.result, name)) for before, after in pairs]
        known = [(before, after) for before, after in values if before is not None and after is not None]
        summary[name] = {
            "paired_episodes": len(known),
            "baseline_observed": sum(before is not None for before, _ in values),
            "candidate_observed": sum(after is not None for _, after in values),
            "baseline_observed_successes": sum(before is True for before, _ in values),
            "candidate_observed_successes": sum(after is True for _, after in values),
            "baseline_successes": sum(before for before, _ in known),
            "candidate_successes": sum(after for _, after in known),
            "wins": sum(not before and after for before, after in known),
            "losses": sum(before and not after for before, after in known),
        }
    times = [(before.result.elapsed_seconds, after.result.elapsed_seconds) for before, after in pairs]
    timed = [(before, after) for before, after in times if before is not None and after is not None]
    summary["timing"] = {
        "paired_episodes": len(timed),
        "baseline_mean_seconds": sum(before for before, _ in timed) / len(timed) if timed else None,
        "candidate_mean_seconds": sum(after for _, after in timed) / len(timed) if timed else None,
    }
    return summary


def compare_rollouts(baseline: Iterable[RolloutRecord], candidate: Iterable[RolloutRecord]) -> dict:
    """Pair unique episode IDs with identical evaluation inputs, regardless of row order."""
    left = rollout_index(baseline)
    right = rollout_index(candidate)
    if not left or left.keys() != right.keys():
        raise ValueError("unpaired rollout episodes")
    groups = {}
    pairs = []
    for key, before in left.items():
        after = right[key]
        if before.case != after.case:
            raise ValueError(f"unpaired rollout episode {key}: group or seed differs, or evaluation inputs changed")
        pairs.append((before, after))
        groups.setdefault(before.case.group, []).append((before, after))
    return {
        "groups": {group: _summarize(rows) for group, rows in groups.items()},
        "total": _summarize(pairs),
        "episodes": [
            {"case": asdict(before.case),
             "baseline": {"rule_version": before.rule_version, **asdict(before.result)},
             "candidate": {"rule_version": after.rule_version, **asdict(after.result)}}
            for before, after in pairs
        ],
    }
