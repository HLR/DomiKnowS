"""Calibrate visual evidence for a DomiKnowS-compiled soft pick preference."""
from dataclasses import dataclass
import math
import re

import torch
from torch import nn
from torch.nn import functional as F

from ..repair.preference import LOWER, MATCH, source_preference

RELATIONS = ("on", "in", "next to", "left of", "right of")
FORMAT = "joint-spatial-pointer-calibration-v1"
MAX_LOGIT_DELTA = 4.

_PICK = re.compile(
    r"^(?:please\s+)?(?:pick(?:\s+up)?|grab|take(?:\s+out)?|fetch)\s+"
    r"(?P<source>.+?)(?:\s+and\s+(?:put|place|drop)\b.*|$)", re.I
)
_PLACE = re.compile(r"^(?:please\s+)?(?:put|place|move)\s+"
                    r"(?P<source>.+)\s+(?:into|onto|in|on)\s+.+$", re.I)
_RELATION = re.compile(
    r"^(?P<object>.+?)\s+(?P<relation>to the left of|to the right of|"
    r"left of|right of|on top of|next to|beside|inside|in|on)\s+(?P<anchor>.+)$", re.I
)
_PHRASE = re.compile(r"[a-zA-Z0-9 -]{2,80}")
_CANONICAL = {"on top of": "on", "inside": "in", "beside": "next to",
              "to the left of": "left of", "to the right of": "right of"}


@dataclass(frozen=True)
class Request:
    object: str
    relation: str
    anchor: str


def _noun(value):
    return re.sub(r"^(?:the|a|an)\s+", "", value.strip().replace("_", " "), flags=re.I)


def request(instruction):
    """Extract one source clause from ordinary action language."""
    if not isinstance(instruction, str) or "\n" in instruction:
        return None
    text = instruction.strip().rstrip(".!?")
    predicate = _PICK.fullmatch(text) or _PLACE.fullmatch(text)
    if not predicate:
        return None
    parsed = _RELATION.fullmatch(predicate["source"])
    if not parsed:
        return None
    obj, anchor = _noun(parsed["object"]), _noun(parsed["anchor"])
    if any(not _PHRASE.fullmatch(value) or re.search(r"\b(?:and|or|except|not)\b", value, re.I)
           for value in (obj, anchor)):
        return None
    relation = parsed["relation"].lower()
    return Request(obj, _CANONICAL.get(relation, relation), anchor)


def observer_prompt(query, left, right):
    if query.relation not in RELATIONS or left == right or min(left, right) < 0:
        raise ValueError("invalid visual relation or candidate pair")
    return (
        "Compare these two numbered objects using the images. "
        f"Which candidate is the {query.object} {query.relation} the {query.anchor}?\n"
        f"A = object {left}\nB = object {right}\n"
        "U = neither, both, or the relationship cannot be determined.\n"
        "Answer with one letter: A, B, or U."
    )


def align(first, reversed_order):
    """Average both choice orders in log-probability space."""
    if first.shape != reversed_order.shape or first.shape[-1] != 3:
        raise ValueError("need aligned A/B/U observer logits")
    return .5 * (F.log_softmax(first, dim=-1) + F.log_softmax(reversed_order[..., (1, 0, 2)], dim=-1))


class RelationHead(nn.Module):
    """Learn symmetric calibration while the visual observer and planner stay frozen."""
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(len(RELATIONS)))
        self.unknown_bias = nn.Parameter(torch.zeros(len(RELATIONS)))

    def forward(self, logits, relation):
        scale = self.log_scale[relation].clamp(-2., 2.).exp()
        offset = self.unknown_bias[relation].clamp(-6., 6.)
        relative = logits - logits.mean(dim=-1, keepdim=True)
        values = relative * scale.unsqueeze(-1)
        return values + torch.stack((offset * 0, offset * 0, offset), dim=-1)


def bias_for(probabilities, threshold):
    """Convert calibrated relation evidence into finite soft scores for two IDs."""
    if len(probabilities) != 3 or not all(math.isfinite(x) and 0. <= x <= 1. for x in probabilities):
        raise ValueError("invalid observer probabilities")
    if not math.isclose(sum(probabilities), 1., rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("observer probabilities are not normalized")
    left, right, unknown = probabilities
    if threshold is None or max(left, right) < threshold or max(left, right) <= unknown:
        return (0., 0.)
    factors = source_preference()
    match, weaker = math.exp(factors[MATCH]), math.exp(factors[LOWER])
    scale = MAX_LOGIT_DELTA / (factors[MATCH] - factors[LOWER])
    # Unknown contributes a neutral factor to both alternatives.
    scores = [scale * math.log(own * match + other * weaker + unknown)
              for own, other in ((left, right), (right, left))]
    top = max(scores)
    return tuple(score - top for score in scores)


@dataclass(frozen=True)
class PointerPreference:
    corrections: dict[int, float]

    def log_bias(self, skill, role, allowed, vocabulary):
        if (skill, role) != ("pick", "target_entity_name"):
            return {}
        return {label: self.corrections[label] for label in allowed if label in self.corrections}
