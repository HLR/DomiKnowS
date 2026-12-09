"""Differentiable replay of categorical decisions with an explicit legal support."""

from collections.abc import Mapping, Sequence
from operator import index
from typing import NamedTuple

import torch

__all__ = ["MaskedPolicyReplay", "replay_masked_policy"]


class MaskedPolicyReplay(NamedTuple):
    """Selected log-probabilities and ragged distributions on the logits device."""

    chosen_log_probs: torch.Tensor
    allowed_log_probs: tuple[torch.Tensor, ...]
    allowed_ids: tuple[torch.Tensor, ...]


def replay_masked_policy(
    logits: torch.Tensor,
    chosen_ids: Sequence[int] | torch.Tensor,
    allowed_ids: Sequence[Sequence[int]],
    *,
    logit_biases: Sequence[Mapping[int, float]] | None = None,
) -> MaskedPolicyReplay:
    """Normalize decision logits on their recorded legal supports.

    ``logits`` has shape ``[decisions, labels]``. Rows may come from a single
    trajectory or from several trajectories. Supply one chosen label and one
    ordered support per row. Supports must be nonempty, contain unique label
    IDs, and include the chosen label. Optional biases are added to the logits
    of legal labels only, before normalization. For exact replay, supply the
    biases and supports used during collection.

    Supports and biases are packed from host metadata. Normalization and
    differentiable scoring run on the logits device. Returned support tensors
    and their log-probabilities preserve the caller's order.
    """
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("policy logits must be a floating-point [decisions, labels] tensor")
    if isinstance(chosen_ids, torch.Tensor):
        if chosen_ids.ndim != 1:
            raise ValueError("chosen IDs must be one-dimensional")
        chosen_ids = chosen_ids.tolist()
    count, label_count = logits.shape
    if len(chosen_ids) != count or len(allowed_ids) != count:
        raise ValueError("each decision needs a chosen ID and a legal support")
    if logit_biases is not None and len(logit_biases) != count:
        raise ValueError("supply one bias mapping per decision")
    if not count:
        return MaskedPolicyReplay(logits.sum(dim=1), (), ())

    chosen = [index(label) for label in chosen_ids]
    supports = [tuple(map(index, support)) for support in allowed_ids]
    for row, (target, support) in enumerate(zip(chosen, supports)):
        legal = set(support)
        if len(legal) != len(support) or any(label < 0 or label >= label_count for label in legal):
            raise ValueError(f"invalid legal support for decision {row}")
        if target not in legal:
            raise ValueError(f"chosen label is outside the legal support for decision {row}")

    lengths = [len(support) for support in supports]
    device = logits.device
    rows = torch.tensor([row for row, size in enumerate(lengths) for _ in range(size)], device=device)
    labels = torch.tensor([label for support in supports for label in support], device=device)
    values = logits[rows, labels]
    if logit_biases is not None and any(logit_biases):
        values = values + values.new_tensor([
            bias.get(label, 0) for bias, support in zip(logit_biases, supports) for label in support
        ])

    masked = torch.full_like(logits, -torch.inf)
    masked[rows, labels] = values
    distribution = torch.distributions.Categorical(logits=masked)
    selected = distribution.log_prob(torch.tensor(chosen, device=device))
    return MaskedPolicyReplay(selected, distribution.logits[rows, labels].split(lengths), labels.split(lengths))
