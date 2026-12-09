import itertools

import pytest
import torch

from domiknows.generation import rank_feasible_candidates, select_feasible_candidate, select_feasible_candidate_batch


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_batch_selection_matches_scalar_parcel_routing(device):
    # Each row contains alternative complete routes. The mask represents the
    # parcel's destination, vehicle clearance and missing route slots.
    rows = list(itertools.product([float("-inf"), -1.0, 2.0, float("inf")], repeat=3))
    masks = list(itertools.product((False, True), repeat=3))
    cases = list(itertools.product(rows, masks))
    scores = torch.tensor([row for row, _ in cases], device=device)
    feasible = torch.tensor([mask for _, mask in cases], device=device)
    expected = []
    for row, mask in cases:
        scalar = select_feasible_candidate(row, mask)
        ranking = rank_feasible_candidates(row, mask)
        assert (ranking[0] if ranking else None) == scalar
        expected.append(-1 if scalar is None else scalar)
    winners = select_feasible_candidate_batch(scores, feasible)
    assert winners.device == scores.device
    assert winners.tolist() == expected


def test_rank_uses_true_scores_and_stable_ties_by_default():
    scores = [90, 1, 1, 1.0000000001]
    feasible = [False, True, True, True]
    assert rank_feasible_candidates(scores, feasible) == (3, 1, 2)
    assert select_feasible_candidate(scores, feasible) == 3
    assert select_feasible_candidate(scores, feasible, index_penalty=1e-9) == 1


def test_selector_validates_inputs_and_handles_empty_and_padded_rows():
    assert select_feasible_candidate_batch(torch.empty(2, 0), torch.empty(2, 0, dtype=torch.bool)).tolist() == [-1, -1]
    assert select_feasible_candidate_batch(torch.empty(0, 2), torch.empty(0, 2, dtype=torch.bool)).tolist() == []
    scores = torch.tensor([[float("nan"), float("-inf")]])
    assert select_feasible_candidate_batch(scores, torch.tensor([[False, True]])).tolist() == [1]
    with pytest.raises(ValueError, match="non-NaN"):
        select_feasible_candidate_batch(scores, torch.tensor([[True, False]]))
    with pytest.raises(ValueError, match="Boolean mask"):
        select_feasible_candidate_batch(scores, torch.ones_like(scores))
    with pytest.raises(ValueError, match="zip"):
        rank_feasible_candidates([1, 2], [True])
