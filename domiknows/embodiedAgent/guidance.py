"""Shared, input-only role grounding, deterministic ranking and training diagnostics."""

import re
from contextlib import contextmanager
from contextvars import ContextVar

from .lifecycle import _notify

_weight = ContextVar("embodied_margin", default=0.0)


@contextmanager
def training_margin(weight):
    if not 0 <= weight <= 1:
        raise ValueError("Progress margin weight must be in [0, 1]")
    token = _weight.set(weight)
    try:
        yield
    finally:
        _weight.reset(token)


def margin_loss(logits, labels):
    """Separate the demonstrated decision from its closest competing label.

    Call after masking padding. Repeated gold actions remain valid supervision.
    """
    import torch

    if not _weight.get() or logits.shape[-1] < 2 or not labels.numel():
        return logits.new_zeros(())
    scores = logits.reshape(-1, logits.shape[-1]).float()
    ids = labels.reshape(-1, 1).to(device=scores.device, dtype=torch.long)
    gold = scores.gather(1, ids)
    other = scores.scatter(1, ids, -torch.inf).amax(-1, keepdim=True)
    return _weight.get() * torch.relu(1 + other - gold).mean()


def named_roles(instruction, table, *, sources, destinations, hints):
    """Resolve unique named roles. Descriptive hints are ranking evidence only."""
    words = re.sub(r"[^a-z0-9]+", " ", str(instruction or "").lower()).strip()
    candidates = {
        i: str(name).lower() for i, name in table.items() if sources(str(name).lower())
    }
    receivers = [i for i, name in table.items() if destinations(str(name).lower())]
    literal = [
        i
        for i, name in candidates.items()
        if f" {name.replace('_', ' ')} " in f" {words} "
    ]
    inferred = [
        i
        for i, name in candidates.items()
        if any(re.search(pattern, words) for pattern in hints.get(name, ()))
    ]
    explicit = (
        literal[0]
        if len(literal) == 1
        and re.match(r"^(?:please )?(?:add|pour|put|pick) ", words)
        and not re.search(r"\b(?:not|except|without|instead|avoid|don t|or)\b", words)
        else None
    )
    hint = inferred[0] if len(inferred) == 1 and not literal else None
    return explicit, receivers[0] if len(receivers) == 1 else None, hint


def ranked_logits(policy, state, logits, step, prefix=()):
    """Only rerank legal decisions. Never change the support of stochastic rollouts."""
    import torch

    guide = getattr(policy, "decision_guide", None)
    if guide is None:
        return logits
    from .planning import SafetyDFA

    if isinstance(policy, SafetyDFA):
        # The supplied logits already contain the intersection mask.
        state = state[0]
    legal = torch.isfinite(logits)
    if not legal.any():
        return logits
    best = int(logits.argmax())
    preference, reason = guide(state)
    result = logits
    if (
        preference is not None
        and 0 <= preference < len(legal)
        and bool(legal[preference])
    ):
        result = logits.clone()
        if (
            preference != best
            and hasattr(guide, "stationary_choice")
            and guide.stationary_choice(state, best, prefix)
        ):
            reason = "unchanged world"
        if reason == "unchanged world" or preference == getattr(guide, "eos", None):
            result[preference] = logits[best] + 1
        else:
            result[preference] += 3.0
    selected = int(result.argmax())
    _notify(
        "decision",
        step=step,
        domain=guide.domain,
        legal=int(legal.sum()),
        model=guide.name(best),
        selected=guide.name(selected),
        preferred=None if preference is None else guide.name(preference),
        reason=reason,
        delta=float((logits[best] - logits[selected]).detach()),
    )
    return result


def physically_possible(
    subject, hand, world, *, release=False, contact=False, placed=()
):
    """Use explicit contrary observations only. An absent observation stays unknown."""
    hands = dict(world.holdings)
    if release:
        if (
            hand in hands
            and hands[hand] != subject
            and (hands[hand] is not None or dict(placed).get(hand) != subject)
        ):
            return False
        if any(other != hand and held == subject for other, held in hands.items()):
            return False
    if contact:
        positive = world.facts.positive
        near = any((r, "character", subject) in positive for r in ("nextto", "near"))
        distant = ("near", "character", subject) in world.facts.negative or (
            "far",
            "character",
            subject,
        ) in positive
        if distant and not near:
            return False
    return True


def placement_receipts(previous, before, after, operation):
    """Match a separate release acknowledgement to a placement by the same hand."""
    records = dict(previous)
    hand = operation.hand
    if operation.grasp or operation.release:
        records.pop(hand, None)
        records = {h: o for h, o in records.items() if o != operation.subject}
    if (
        operation.relation
        and operation.release
        and operation.subject
        and dict(before.holdings).get(hand) == operation.subject
        and dict(after.holdings).get(hand) is None
    ):
        records[hand] = operation.subject
    return tuple(sorted(records.items()))


class PointerGuide:
    domain = "vlabench"

    def __init__(self, vocabulary, hint):
        self.vocab = vocabulary
        self.name = vocabulary.token_for_label
        self.hint = hint

    def __call__(self, state):
        if (
            self.hint is not None
            and getattr(state.semantic, "skill", None) == "pick"
            and state.semantic.pending_argument == "target_entity_name"
            and "obj:" + str(self.hint) in self.vocab.tokens
        ):
            return self.vocab.label_for_token(
                "obj:" + str(self.hint)
            ), "instruction cue"
        return None, "role mask"
