from dataclasses import replace

import pytest

from domiknows.generation import (
    RolloutCase, RolloutRecord, RolloutResult, compare_rollouts, evaluate_paired_rollouts,
)
from domiknows.generation.rule_revision import RuleDomain, RuleRevisionEngine


def test_paired_runner_preserves_snapshot_and_both_goal_results_on_the_same_cohort():
    baseline = RuleRevisionEngine(RuleDomain("sorting", (), (), ())).active
    candidate = replace(baseline, version=1)
    expected = (RolloutCase("parcel-a", "sorting", 17, "scene-a", "send-to-b"),
                RolloutCase("parcel-b", "sorting", 22, "scene-b", "send-to-b"))
    calls = []

    def evaluate(cases, snapshot):
        calls.append((cases, snapshot))
        revised = snapshot is candidate
        return [RolloutRecord(case, snapshot.version, result=RolloutResult(
            original_goal_success=None if case.episode_id == "parcel-b" else not revised,
            revised_goal_success=revised, elapsed_seconds=1.0 + revised,
        )) for case in reversed(cases)]

    result = evaluate_paired_rollouts(expected, evaluate, baseline_snapshot=baseline, candidate_snapshot=candidate)
    assert calls[0][0] is calls[1][0]
    assert calls == [(expected, baseline), (expected, candidate)]
    assert tuple(row.case for row in result.baseline) == expected
    assert tuple(row.case for row in result.candidate) == expected
    report = result.summarize()
    assert report["total"]["original_goal_success"]["losses"] == 1
    assert report["total"]["original_goal_success"]["paired_episodes"] == 1
    assert report["total"]["revised_goal_success"]["wins"] == 2
    assert report["total"]["timing"]["candidate_mean_seconds"] == 2.0
    assert report["episodes"][0]["baseline"]["rule_version"] == 0
    assert report["episodes"][0]["candidate"]["rule_version"] == 1


def test_paired_runner_detects_an_episode_both_arms_would_omit_and_wrong_rule_version():
    cases = (RolloutCase("expected", "task", 1), RolloutCase("missing", "task", 2))
    with pytest.raises(ValueError, match="missing=.*missing"):
        evaluate_paired_rollouts(cases, lambda cohort, _: [RolloutRecord(cohort[0])],
                                 baseline_snapshot=None, candidate_snapshot=None)
    snapshot = RuleRevisionEngine(RuleDomain("sorting", (), (), ())).active
    with pytest.raises(ValueError, match="rule version 4, expected 0"):
        evaluate_paired_rollouts(cases, lambda cohort, _: [RolloutRecord(case, 4) for case in cohort],
                                 baseline_snapshot=snapshot, candidate_snapshot=snapshot)


def test_paired_runner_can_compare_checkpoints_without_rule_snapshots():
    case = RolloutCase("episode", "task", 5)

    def collect(cases, snapshot, success):
        assert snapshot is None
        return [RolloutRecord(row, result=RolloutResult(original_goal_success=success)) for row in cases]

    compared = evaluate_paired_rollouts([case], lambda cases, snapshot: collect(cases, snapshot, False),
                                         evaluate_candidate=lambda cases, snapshot: collect(cases, snapshot, True))
    assert compared.summarize()["total"]["original_goal_success"]["wins"] == 1


@pytest.mark.parametrize("change", [{"input_fingerprint": "other"}, {"revised_goal_id": "other"}])
def test_offline_comparison_rejects_different_task_inputs_or_goal_labels(change):
    case = RolloutCase("episode", "task", 9, "scene-fingerprint", "goal-id")
    with pytest.raises(ValueError, match="evaluation inputs changed"):
        compare_rollouts([RolloutRecord(case)], [RolloutRecord(replace(case, **change))])
