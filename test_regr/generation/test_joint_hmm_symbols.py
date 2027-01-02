"""A permutation of HMM emission columns must preserve the output language."""

import pytest
import torch

from domiknows.generation import (
    BuchiAutomaton, DFA, DiscreteHMM, HMMDFABuchiDecoder, TokenVocabulary,
)
from domiknows.generation.applications.hmm_utils import static_hmm_teacher_forced_log_probs


@pytest.mark.parametrize("search", ["greedy", "sample", "beam"])
@pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (2, 0, 1)])
def test_joint_decoder_respects_hmm_symbol_order(search, order):
    vocab = TokenVocabulary(["end", "A", "B"], eos_token="end")
    dfa = DFA(frozenset({0, 1, 2}), frozenset(vocab.alphabet),
              {(0, 1): 1, (0, 2): 1, (1, 0): 2}, 0, frozenset({2}))
    monitor = BuchiAutomaton({0}, {1, 2}, {(0, 1): {0}, (0, 2): {0}}, 0, {0})
    probabilities = {0: .2, 1: 0., 2: .8}
    hmm = DiscreteHMM([[1.]], [[probabilities[k] for k in order]], [1.],
                      symbols=order, normalize=False)
    decoder = HMMDFABuchiDecoder(dfa=dfa, vocabulary=vocab, scorer_head=hmm, buchi=monitor)
    result, = decoder.decode([99], search=search, max_new_tokens=2)
    assert result.accepted and result.labels == [2, 0]
    assert hmm.symbols == order
    log_probs = static_hmm_teacher_forced_log_probs(hmm, torch.tensor([2, 0]))
    assert log_probs[0, 2].exp().item() == pytest.approx(.8)
    assert log_probs[1, 0].exp().item() == pytest.approx(.2)


def test_joint_symbol_permutation_preserves_hidden_state_posterior():
    vocab = TokenVocabulary(["end", "A", "B"], eos_token="end")
    dfa = DFA(frozenset({0, 1, 2}), frozenset(vocab.alphabet),
              {(0, 2): 1, (1, 0): 2}, 0, frozenset({2}))
    monitor = BuchiAutomaton({0}, {2}, {(0, 2): {0}}, 0, {0})
    hmm = DiscreteHMM([[1., 0.], [0., 1.]], [[.6, .3, .1], [.2, .4, .4]],
                      [.5, .5], symbols=(2, 0, 1), normalize=False)
    decoder = HMMDFABuchiDecoder(dfa=dfa, vocabulary=vocab, scorer_head=hmm, buchi=monitor)
    result, = decoder.decode([99], max_new_tokens=2)
    # The hidden state stays fixed, so the two path masses are .09 and .04.
    assert result.final_hmm_belief.tolist() == pytest.approx([9/13, 4/13])
