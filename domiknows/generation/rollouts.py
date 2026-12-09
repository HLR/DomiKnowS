"""Records shared by policy replay, rule revision, and paired evaluation."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from operator import index

from .policy_replay import replay_masked_policy
from .rule_revision.rules import TransitionEvidence


@dataclass(frozen=True)
class RolloutCase:
    episode_id: str
    group: str
    seed: int | None = None
    input_fingerprint: str | None = None
    revised_goal_id: str | None = None

    def __post_init__(self):
        if not self.episode_id or not self.group:
            raise ValueError("a rollout case needs an episode ID and group")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("rollout seeds must be nonnegative integers")
        if any(value is not None and (not isinstance(value, str) or not value)
               for value in (self.input_fingerprint, self.revised_goal_id)):
            raise ValueError("rollout fingerprints and revised goal IDs must be nonempty strings")


@dataclass(frozen=True)
class PolicyDecision:
    chosen_id: int
    allowed_ids: tuple[int, ...]
    logit_biases: tuple[tuple[int, float], ...] = ()
    log_probability: float | None = None

    def __post_init__(self):
        chosen = index(self.chosen_id)
        allowed = tuple(map(index, self.allowed_ids))
        biases = {index(label): float(bias) for label, bias in self.logit_biases}
        legal = set(allowed)
        if any(label < 0 for label in legal) or len(allowed) != len(legal) or chosen not in legal:
            raise ValueError("a policy decision needs unique legal label IDs and a legal choice")
        if (len(biases) != len(self.logit_biases) or not biases.keys() <= legal
                or any(not isfinite(value) for value in biases.values())):
            raise ValueError("policy decision biases must be finite and target distinct legal labels")
        logprob = None if self.log_probability is None else float(self.log_probability)
        if logprob is not None and not isfinite(logprob):
            raise ValueError("a recorded policy log probability must be finite")
        object.__setattr__(self, "chosen_id", chosen)
        object.__setattr__(self, "allowed_ids", allowed)
        object.__setattr__(self, "logit_biases", tuple(biases.items()))
        object.__setattr__(self, "log_probability", logprob)

    @classmethod
    def from_trace(cls, row: Mapping):
        """Read the label/allowed/logprob format used by decision collectors."""
        biases = tuple((int(label), bias) for label, bias in row.get("logit_biases", {}).items())
        return cls(row["label"], row["allowed"], biases, row.get("logprob"))

    def to_trace(self) -> dict:
        row = {"label": self.chosen_id, "allowed": list(self.allowed_ids), "logprob": self.log_probability}
        if self.logit_biases:
            row["logit_biases"] = dict(self.logit_biases)
        return row


@dataclass(frozen=True)
class RolloutResult:
    original_goal_success: bool | None = None
    revised_goal_success: bool | None = None
    valid: bool | None = None
    elapsed_seconds: float | None = None

    def __post_init__(self):
        signals = (self.original_goal_success, self.revised_goal_success, self.valid)
        if any(value is not None and type(value) is not bool for value in signals):
            raise ValueError("rollout outcomes must be Boolean or unknown")
        if self.elapsed_seconds is not None and (not isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0):
            raise ValueError("rollout timing must be finite and nonnegative")


@dataclass(frozen=True)
class RolloutRecord:
    """One episode with independent planner decisions and executed transitions.

    Decisions address rows of a model's logits. Executed transitions have
    their own step IDs since one symbolic action can require multiple tokens.
    """

    case: RolloutCase
    rule_version: int | None = None
    decisions: tuple[PolicyDecision, ...] = ()
    transitions: tuple[TransitionEvidence, ...] = ()
    result: RolloutResult = RolloutResult()

    def __post_init__(self):
        if self.rule_version is not None and (type(self.rule_version) is not int or self.rule_version < 0):
            raise ValueError("a pinned rule version must be a nonnegative integer")
        transitions = tuple(self.transitions)
        previous = -1
        for transition in transitions:
            if (transition.episode_id != self.case.episode_id or type(transition.step_id) is not int
                    or transition.step_id <= previous):
                raise ValueError("transitions need matching episode IDs and increasing step IDs")
            previous = transition.step_id
        object.__setattr__(self, "transitions", transitions)
        object.__setattr__(self, "decisions", tuple(self.decisions))

    def replay(self, logits):
        """Replay with the recorded supports and biases on the logits device."""
        return replay_masked_policy(logits, [row.chosen_id for row in self.decisions],
                                    [row.allowed_ids for row in self.decisions],
                                    logit_biases=[dict(row.logit_biases) for row in self.decisions])


def rollout_index(records: Iterable[RolloutRecord]) -> dict[str, RolloutRecord]:
    indexed = {}
    for record in records:
        key = record.case.episode_id
        if key in indexed:
            raise ValueError(f"duplicate rollout episode {key}")
        indexed[key] = record
    return indexed
