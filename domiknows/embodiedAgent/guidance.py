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


def margin_loss(logits, labels, allowed=None, *, eos=None):
    """Separate the demonstrated decision from its closest competing label.

    Call after masking padding. Repeated gold actions remain valid supervision.
    """
    import torch

    if not _weight.get() or logits.shape[-1] < 2 or not labels.numel():
        return logits.new_zeros(())
    scores = logits.reshape(-1, logits.shape[-1]).float()
    ids = labels.reshape(-1, 1).to(device=scores.device, dtype=torch.long)
    gold = scores.gather(1, ids)
    if allowed is not None:
        # Keep CE supervision on disagreements, rank only admitted decisions.
        mask = torch.zeros_like(scores, dtype=torch.bool)
        pairs = [(row, int(label)) for row, choices in allowed.items() for label in choices]
        if pairs:
            rows, cols = zip(*pairs)
            mask[list(rows), list(cols)] = True
        mask = mask & mask.gather(1, ids)
        scores = scores.masked_fill(~mask, -torch.inf)
    # Train against several competing bindings. Single-choice rows retain
    # zero loss and neither padding nor illegal actions contribute gradients.
    rivals = scores.scatter(1, ids, -torch.inf).topk(min(3, scores.shape[1]-1), dim=-1).values
    other = rivals[:, :1]
    penalties = torch.relu(1 + rivals - gold)
    hinge = .5 * penalties[:, :1] + .5 * penalties.sum(-1, keepdim=True) / torch.isfinite(
        rivals).sum(-1, keepdim=True).clamp_min(1)
    # Give the first teacher-forced divergence in each plan additional
    # supervision. Excluded and forced rows cannot consume that bonus.
    missed = (other.detach() > gold.detach()) & torch.isfinite(other)
    count = missed.long().cumsum(0)
    ends = ids.eq(eos) if eos is not None else torch.zeros_like(missed)
    boundary = torch.where(ends, count, 0).cummax(0).values
    prior = torch.cat((torch.zeros_like(boundary[:1]), boundary[:-1]))
    first = missed & (count - prior == 1)
    weight = torch.isfinite(other).float() * (1 + missed.float() + 3 * first.float())
    return _weight.get() * (weight * hinge).sum() / weight.sum().clamp_min(1)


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


def ranked_logits(policy, state, logits, step, prefix=(), *, raw=None):
    """Only rerank legal decisions. Never change the support of stochastic rollouts."""
    import torch

    guide = getattr(policy, "decision_guide", None)
    if guide is None:
        return logits
    from .planning import SafetyDFA

    if isinstance(policy, SafetyDFA):
        # The supplied logits already contain the intersection mask.
        state = state[0]
    legal = torch.isfinite(logits) & (logits > -1e9)
    if not legal.any():
        return logits
    best = int(logits.argmax())
    preference, reason = guide(state)
    if (getattr(guide, "ranked_state", None) == state
            and reason in {"verified goal progress", "unchanged world"}):
        # Every candidate already has a verified suffix. Keep learned order.
        preference, reason = None, "certified alternatives"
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
        if reason in {"unchanged world", "explicit role", "task variant"} or preference == getattr(guide, "eos", None):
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
        unmasked_model=guide.name(int(raw.argmax())) if raw is not None else None,
        selected=guide.name(selected),
        preferred=None if preference is None else guide.name(preference),
        reason=reason,
        delta=float((logits[best] - logits[selected]).detach()),
    )
    return result


def supports_posture(action, entity, facts):
    """Recognize posture supports in the VirtualHome object vocabulary."""
    if action not in ("sit", "lie"):
        return True
    kind = entity.rsplit("_", 1)[0]
    if (("sittable" if action == "sit" else "lieable"), entity) in facts:
        return True
    beds = {"bed", "sofa", "couch", "daybed", "sofabed", "loveseat", "mattress"}
    seats = {"chair", "armchair", "stool", "bench", "toilet", "office_chair", "seat", "ottoman"}
    return kind in beds or (action == "sit" and kind in seats)


def physically_possible(
    subject, hand, world, *, release=False, contact=False, placed=()
):
    """Use explicit contrary observations only. An absent observation stays unknown."""
    hands = dict(world.holdings)
    from .obligations import holds, some
    allowed = holds("release_allowed", release=release, known=hand in hands,
                    matches=hands.get(hand) == subject, empty=hands.get(hand) is None,
                    receipt=dict(placed).get(hand) == subject,
                    other_holds=some(obj == subject for other, obj in hands.items() if other != hand))
    positive = world.facts.positive
    access = holds("accessible", contact=contact, near=("near", "character", subject) in positive,
                   adjacent=("nextto", "character", subject) in positive,
                   far=("far", "character", subject) in positive,
                   negative_near=("near", "character", subject) in world.facts.negative)
    return holds("all", a=allowed, b=access)


def placement_receipts(previous, before, after, operation):
    """Match a separate release acknowledgement to a placement by the same hand."""
    from .history import receipts
    prior = {((hand, None, ()), obj) for hand, obj in previous}
    return tuple(sorted((key[0], obj) for key, obj in receipts(prior, before, after, operation, ())))


def role_hints(instruction, entities):
    """Resolve unique mentions by role, leaving ambiguous pointers to the model."""
    def words(text):
        return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))

    text = words(instruction)
    if re.search(r"\b(not|without|avoid|except|instead|or)\b", text):
        return {}
    parts = re.split(r"\b(?:into|onto|to|on)\b", text)
    result = {}
    for role, phrase in (("target_entity_name", parts[0]),
                         ("target_container_name", parts[-1] if len(parts) > 1 else "")):
        candidates = []
        for i, raw in entities.items():
            name = words(raw)
            inside = name.endswith(" inside")
            noun = name.removesuffix(" inside")
            if not noun or f" {noun} " not in f" {phrase} ":
                continue
            if inside and not re.search(rf"\b{re.escape(noun)} (in|inside)\b", phrase):
                continue
            candidates.append((len(noun.split()) + int(inside), i))
        if candidates:
            best = max(score for score, _ in candidates)
            ids = [i for score, i in candidates if score == best]
            if len(ids) == 1:
                result[role] = ids[0]
    return result


class PointerGuide:
    domain = "vlabench"

    def __init__(self, vocabulary, hint, *, roles=None, sequence=()):
        self.vocab = vocabulary
        self.name = vocabulary.token_for_label
        self.hint = hint
        self.roles = roles or {}
        self.sequence = sequence

    def __call__(self, state):
        sem = state.semantic
        role = getattr(sem, "pending_argument", None)
        if role in self.roles and (role != "target_entity_name" or sem.skill == "pick"):
            token = "obj:" + str(self.roles[role])
            if token in self.vocab.tokens:
                return self.vocab.label_for_token(token), "explicit role"
        if self.sequence and not role:
            index = sem.semantic.completed_operations + int(sem.skill is not None)
            if index == len(self.sequence):
                return self.vocab.eos_label, "task variant"
            if index < len(self.sequence):
                token = "skill:" + self.sequence[index]
                if token in self.vocab.tokens:
                    return self.vocab.label_for_token(token), "task variant"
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
