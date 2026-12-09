import json
import threading

import pytest
import torch

from domiknows.generation import (
    BatchTransfer, PolicyDecision, RolloutCase, RolloutRecord, RolloutResult, collect_batched_rollouts,
    collate_sequence_inputs, compare_rollouts, select_feasible_candidate,
)
from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import GroundedAction, Outcome, RuleRevisionEngine, TransitionEvidence


def test_record_reuses_rollout_bias_and_preserves_independent_transition_steps():
    decision = PolicyDecision(1, (0, 1), ((1, 0.8),), -0.37)
    from_json = PolicyDecision.from_trace(json.loads(json.dumps(decision.to_trace())))
    assert from_json == decision
    transition = TransitionEvidence("scene-1", 4, GroundedAction("scan", ("parcel",)),
                                    FactState(), FactState(), Outcome.OTHER_FAILURE, "fixture")
    record = RolloutRecord(RolloutCase("scene-1", "sorting", 17), 2,
                           decisions=[decision], transitions=[transition])
    logits = torch.zeros(1, 3, requires_grad=True)
    replay = record.replay(logits)
    torch.testing.assert_close(replay.chosen_log_probs, torch.tensor([0.0, 0.8]).log_softmax(0)[1:])
    replay.chosen_log_probs.sum().backward()
    assert logits.grad[0, 2] == 0
    assert record.transitions[0].outcome is Outcome.OTHER_FAILURE
    with pytest.raises(ValueError, match="matching episode IDs"):
        RolloutRecord(RolloutCase("different", "sorting"), transitions=[transition])
    with pytest.raises(ValueError, match="increasing step IDs"):
        RolloutRecord(record.case, transitions=[transition, transition])


def test_rule_revision_keeps_episode_cohorts_disjoint_even_without_observations():
    discovery = RolloutRecord(RolloutCase("discovery", "sorting"))
    validation = RolloutRecord(RolloutCase("validation", "sorting"))
    transition = TransitionEvidence("discovery", 0, GroundedAction("scan", ("parcel",)),
                                    FactState(), FactState(), Outcome.UNKNOWN, "fixture", observed=False)

    class Engine:
        def revise(self, discovery, held_out, regression_check, **options):
            assert tuple(discovery) == (transition,)
            assert tuple(held_out) == ()
            return "version"

    assert RuleRevisionEngine.revise_rollouts(
        Engine(), [RolloutRecord(discovery.case, transitions=[transition])], [validation], bool,
    ) == "version"
    with pytest.raises(ValueError, match="disjoint"):
        RuleRevisionEngine.revise_rollouts(Engine(), [discovery], [discovery], bool)


def test_rollout_comparison_pairs_seeds_and_reports_goal_types_independently():
    a, b = RolloutCase("a", "sorting", 7), RolloutCase("b", "sorting", 8)
    baseline = [RolloutRecord(a, 0, result=RolloutResult(True, False, True, 2.0)),
                RolloutRecord(b, 0, result=RolloutResult(False))]
    candidate = [RolloutRecord(b, 1, result=RolloutResult(True, True)),
                 RolloutRecord(a, 1, result=RolloutResult(False, True, False, 1.0))]
    totals = compare_rollouts(baseline, candidate)["total"]
    assert totals["original_goal_success"]["losses"] == totals["original_goal_success"]["wins"] == 1
    assert totals["revised_goal_success"] == {
        "paired_episodes": 1, "baseline_observed": 1, "candidate_observed": 2,
        "baseline_observed_successes": 0, "candidate_observed_successes": 2,
        "baseline_successes": 0, "candidate_successes": 1, "wins": 1, "losses": 0,
    }
    assert totals["valid"]["losses"] == 1
    assert totals["timing"] == {"paired_episodes": 1, "baseline_mean_seconds": 2.0, "candidate_mean_seconds": 1.0}
    with pytest.raises(ValueError, match="seed differs"):
        compare_rollouts(baseline[:1], [RolloutRecord(RolloutCase("a", "sorting", 9))])
    with pytest.raises(ValueError, match="duplicate"):
        compare_rollouts(baseline * 2, candidate)


def test_scheduler_batches_requests_and_closes_each_episode_on_its_worker():
    cases = [RolloutCase("a", "sorting", 1), RolloutCase("b", "sorting", 2)]
    caller = threading.get_ident()
    opened, closed, calls = {}, {}, []

    def run(case):
        opened[case] = threading.get_ident()
        try:
            answer = yield case.seed
            if case.seed == 1:
                answer = yield answer + 10
            expected = 24 if case.seed == 1 else 4
            return RolloutRecord(case, 3, result=RolloutResult(original_goal_success=answer == expected))
        finally:
            closed[case] = threading.get_ident()

    def infer(requests):
        assert threading.get_ident() == caller
        calls.append(list(requests))
        return [request * 2 for request in requests]

    result = collect_batched_rollouts(cases, run, infer, batch_size=2)
    assert [row.case for row in result] == cases
    assert all(row.result.original_goal_success and row.rule_version == 3 for row in result)
    assert calls == [[1, 2], [12]]
    assert opened == closed and all(worker != caller for worker in closed.values())
    closed.clear()
    with pytest.raises(ValueError, match="one prediction"):
        collect_batched_rollouts(cases, run, lambda requests: [], batch_size=2)
    assert opened == closed


def test_shared_collation_and_selection_are_model_independent():
    rows = [{"input_ids": torch.tensor([[1, 2]])}, {"input_ids": torch.tensor([[3]])}]
    result = collate_sequence_inputs(rows, {"input_ids": 9})
    assert result["input_ids"].tolist() == [[1, 2], [3, 9]]
    assert result["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert collate_sequence_inputs([{"image": torch.zeros(2), **rows[0]}, rows[1]], {"input_ids": 0}) is None
    assert select_feasible_candidate([90, 1, 1], [False, True, True]) == 1
    assert select_feasible_candidate([1, 2], [False, False]) is None
    assert BatchTransfer("cuda").pin_memory and not BatchTransfer("cpu").pin_memory
    assert BatchTransfer("cpu").move(rows[0]["input_ids"])[0] is rows[0]["input_ids"]
