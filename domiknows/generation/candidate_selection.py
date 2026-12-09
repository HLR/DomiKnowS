"""Exact selection over a set of complete candidates with known feasibility."""

from collections.abc import Iterable
from math import isfinite, isnan

import torch


def _feasible_scores(scores, feasible, index_penalty):
    if not isfinite(index_penalty) or index_penalty < 0:
        raise ValueError("the candidate index penalty must be finite and nonnegative")
    for index, (score, allowed) in enumerate(zip(scores, feasible, strict=True)):
        if allowed:
            adjusted = float(score) - index * index_penalty
            if isnan(adjusted):
                raise ValueError("feasible candidates require a non-NaN score")
            yield index, adjusted


def select_feasible_candidate(scores: Iterable[float], feasible: Iterable[bool], *,
                              index_penalty: float = 0.0) -> int | None:
    """Return the best feasible index, or None if the feasible set is empty.

    Ties favor the earlier input. Some legacy objectives subtract a small
    per-index penalty even on unequal scores. Supply it explicitly when
    reproducing one of those objectives.
    """
    winner = max(_feasible_scores(scores, feasible, index_penalty), key=lambda candidate: candidate[1], default=None)
    return None if winner is None else winner[0]


def rank_feasible_candidates(scores: Iterable[float], feasible: Iterable[bool]) -> tuple[int, ...]:
    """Return only feasible indices by descending score, breaking ties by input order."""
    ranked = sorted(_feasible_scores(scores, feasible, 0.0), key=lambda candidate: candidate[1], reverse=True)
    return tuple(index for index, _ in ranked)


def select_feasible_candidate_batch(scores: torch.Tensor, feasible: torch.Tensor) -> torch.Tensor:
    """Return a winner per row of a floating-point ``[batch, candidates]`` matrix.

    The Boolean feasibility mask shares the scores' shape and device. False
    entries may stand for padding or rejected candidates. The earliest feasible
    index wins ties. A row without any feasible candidate returns -1. Results
    remain on the input device, with one aggregate check for feasible NaNs.
    """
    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("candidate scores must be a floating-point [batch, candidates] tensor")
    if feasible.dtype != torch.bool or feasible.device != scores.device or feasible.shape != scores.shape:
        raise ValueError("candidate feasibility must be a Boolean mask on the scores' shape and device")
    if not scores.shape[1]:
        return torch.full((scores.shape[0],), -1, dtype=torch.long, device=scores.device)
    if (scores.isnan() & feasible).any():
        raise ValueError("feasible candidates require a non-NaN score")
    best_score = scores.masked_fill(~feasible, -torch.inf).amax(dim=1, keepdim=True)
    # Keep feasibility separate so a rejected -inf cannot beat a feasible -inf.
    winners = feasible & (scores == best_score)
    return winners.int().argmax(dim=1).masked_fill(~winners.any(dim=1), -1)
