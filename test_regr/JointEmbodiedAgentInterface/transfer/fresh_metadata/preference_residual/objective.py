"""Train the pointer correction that the planner actually uses at decoding."""

import torch
import torch.nn.functional as F

from ...repair.preference import LOWER, MATCH, source_preference


def deployed_scores(head, step, features, visible, vocabulary):
    """Keep the original DFA indices and all legal competitors."""
    scores = head(step["query"].detach(), features, visible)
    logits = step["logits"].detach() + head.residual(scores, step["role"], visible, vocabulary)
    allowed = step["allowed"]
    return logits.index_select(0, allowed), (allowed == step["target"]).nonzero().flatten()


def loss_for_pointer(head, step, features, visible, vocabulary, *, preference):
    combined, target = deployed_scores(head, step, features, visible, vocabulary)
    if target.numel() != 1:
        raise ValueError("the reference pointer must appear exactly once in the legal set")
    ce = F.cross_entropy(combined[None], target)
    zero = ce.new_zeros(())
    if not preference or not step["evidence_negative_labels"]:
        return ce, zero, 0

    evidence = step["allowed"].new_tensor(step["evidence_negative_labels"])
    offset = torch.isin(step["allowed"], evidence).nonzero().flatten()
    if offset.numel() == 0 or bool(torch.isin(target, offset).any()):
        raise ValueError("evidence negatives must be legal alternatives")
    alternatives = combined.index_select(0, offset)
    hardest = alternatives.detach().argsort(descending=True, stable=True)[:3]
    factors = source_preference()
    weight = factors[MATCH] - factors[LOWER]
    if weight <= 0:
        raise ValueError("compiled preference must favor the supported candidate")
    gap = alternatives.index_select(0, hardest) - combined[target]
    return ce, weight * F.softplus(gap).mean(), hardest.numel()
