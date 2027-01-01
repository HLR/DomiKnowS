import pytest
import torch

from domiknows.generation import (
    BuchiAutomaton, BuchiGenerationHead, CompactLabelSequenceModel,
    GenerationCandidate, HybridController, TokenVocabulary, required_token_dfa,
)


@pytest.fixture
def setup_head():
    vocab = TokenVocabulary(["end", "a", "b"], eos_token="end")
    # Both branches live forever, but only b supports the specified tail.
    machine = BuchiAutomaton({0, 1, 2}, {1, 2},
                             {(0, 1): {1}, (0, 2): {2}, (1, 1): {1}, (2, 2): {2}},
                             0, {1, 2})
    head = BuchiGenerationHead(machine, label_count=vocab.label_count,
                               label_to_token_id=[10, 11, 12, None], loop=[2])
    return vocab, head


@pytest.mark.parametrize("method", ["greedy_label_inference", "beam_label_inference", "sample_label_inference"])
def test_fixed_tail_search_ignores_prompt_and_prunes_wrong_cycle(setup_head, method):
    vocab, head = setup_head
    assert isinstance(head, CompactLabelSequenceModel)
    result = getattr(head, method)(vocab, [11], max_new_tokens=3)
    assert result.accepted
    assert result.token_ids == [11, 12, 12, 12]
    assert head.automaton.accepts_lasso(result.labels, head.loop)


def test_hybrid_without_backend_and_reranking(setup_head):
    vocab, head = setup_head
    controller = HybridController(vocabulary=vocab, scorer_head=head)
    ranked = controller.generate_verify_rerank([11], 1, decode_strategy="buchi", max_new_tokens=2)
    assert ranked[0].candidate.labels == [2, 2]
    assert ranked[0].candidate.metadata["decode_strategy"] == "product_buchi_dfa"
    assert ranked[0].score.accepted
    assert not controller.score_candidate([11], GenerationCandidate(labels=[1])).accepted


def test_compose_graph_constraint_and_score_batched_prefixes(setup_head):
    vocab, fixed = setup_head
    head = BuchiGenerationHead(fixed.automaton, label_count=4, label_to_token_id=fixed.label_to_token_id)
    result = head.greedy_label_inference(vocab, [99], required_token_dfa(vocab, "b"), max_new_tokens=2)
    assert result.accepted and result.labels == [2, 2]
    scores = head.sequence_log_probs([[1, 1], [2, -1]], lengths=[2, 1])
    assert scores.shape == (2, 2, 4)
    assert scores[0, 0].exp().tolist() == pytest.approx([0, .5, .5, 0])
    assert scores[0, 1].exp().tolist() == [0, 1, 0, 0]
    assert not scores[1, 1].any()
    (-scores[0, 0, 1]).backward()
    assert head.label_logits.grad.tolist() == pytest.approx([0, -.5, .5, 0])


def test_no_accepting_cycle_fails_before_generation():
    with pytest.raises(ValueError, match="no accepting continuation"):
        BuchiGenerationHead(BuchiAutomaton({0}, {0}, {}, 0, {0}), label_count=1)


def test_tail_phase_changes_valid_stopping_points():
    vocab = TokenVocabulary(["end", "a", "b"], eos_token="end")
    machine = BuchiAutomaton({0, 1}, {1, 2}, {(0, 1): {1}, (1, 2): {0}}, 0, {1})
    head = BuchiGenerationHead(machine, label_count=4, loop=[1, 2])
    assert head.prefix_dfa.accepts([1, 2])
    assert not head.prefix_dfa.accepts([1])
    controller = HybridController(vocabulary=vocab, scorer_head=head)
    assert not controller.score_candidate([99], GenerationCandidate(labels=[1])).accepted
    result = controller.generate_verify_rerank([99], 1, max_new_tokens=2)[0]
    assert result.candidate.labels == [1, 2]
    assert result.score.accepted


def test_eos_stops_without_appending_tail():
    vocab = TokenVocabulary(["end", "a"], eos_token="end")
    machine = BuchiAutomaton({0, 1}, {0, 1}, {(0, 0): {1}, (1, 1): {1}}, 0, {1})
    head = BuchiGenerationHead(machine, label_count=3, loop=[1])
    result = head.greedy_label_inference(vocab, [99], max_new_tokens=5)
    assert result.accepted and result.labels == [0]
