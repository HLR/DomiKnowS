"""Policy certainty, calibration evidence, and episode-level validation weights."""

from dataclasses import dataclass
from math import fsum, isclose, isfinite
from numbers import Real

from ...graph.logicalConstrain import normalize_certainty


def checked_certainty(p):
    if p is not None and (isinstance(p, bool) or not isinstance(p, Real) or not isfinite(p) or not 0 <= p <= 100):
        raise ValueError("certainty must be a finite number between 0 and 100")
    return normalize_certainty(p)


@dataclass(frozen=True)
class CertaintyTarget:
    kind: str
    key: str
    scope: str | None = None

    def __post_init__(self):
        if self.kind not in {"rule", "predicate", "skill", "working_goal", "task_goal", "sequence"} or not self.key:
            raise ValueError("certainty requires a supported definition kind and key")
        if self.scope is not None and self.scope != self.key:
            raise ValueError("a scoped certainty target uses the task scope as its key")
        if self.kind in {"working_goal", "task_goal", "sequence"}:
            object.__setattr__(self, "scope", self.key)
        elif self.scope is not None:
            raise ValueError("rule, predicate and skill certainty is domain-wide")


@dataclass(frozen=True)
class CertaintyEvidence:
    target: CertaintyTarget
    version: int
    episode_id: str
    case_id: str
    supported: bool | None
    provenance: str
    definition_id: str
    observed: bool = True

    @property
    def id(self):
        return self.episode_id, self.case_id


@dataclass(frozen=True)
class CertaintyEdit:
    target: CertaintyTarget
    discovery: tuple[CertaintyEvidence, ...]

    def __post_init__(self):
        object.__setattr__(self, "discovery", tuple(self.discovery))
        if any(not isinstance(row, CertaintyEvidence) for row in self.discovery):
            raise TypeError("certainty discovery requires CertaintyEvidence records")


@dataclass(frozen=True)
class WeightedEvidence:
    prior_p: float | None
    proposed_p: float | None
    support: float
    regression: float
    budget: float
    blocked: bool = False

    @property
    def net(self):
        return self.support - self.regression

    @property
    def passes(self):
        return (not self.blocked and (self.regression <= self.budget or isclose(self.regression, self.budget))
                and self.net > 0 and not isclose(self.support, self.regression))


def weigh_evidence(support, regressions, prior, proposed, budget, *, protected=False):
    support_weight = proposed if proposed is not None else prior
    regression_weight = max(value for value in (prior, proposed) if value is not None)
    return WeightedEvidence(prior, proposed, len({row[0] for row in support}) * support_weight,
                            len({row[0] for row in regressions}) * regression_weight, budget,
                            bool(regressions) and (protected or regression_weight == 1))


def episode_labels(rows, target, version, definition_id):
    labels, ids = {}, set()
    for row in rows:
        if (not isinstance(row, CertaintyEvidence) or row.target != target or row.version != version
                or row.definition_id != definition_id
                or not all((row.episode_id, row.case_id, row.provenance)) or type(row.observed) is not bool
                or row.supported is not None and type(row.supported) is not bool):
            raise ValueError("certainty evidence must identify the exact definition and snapshot, with provenance")
        if row.id in ids:
            raise ValueError("duplicate certainty evidence case")
        ids.add(row.id)
        if row.observed and row.supported is not None:
            labels.setdefault(row.episode_id, set()).add(row.supported)
    if any(len(values) > 1 for values in labels.values()):
        raise ValueError("conflicting certainty labels in one episode")
    return {episode: next(iter(values)) for episode, values in labels.items()}


def squared_error(labels, p):
    return fsum((p - label) ** 2 for label in labels) / len(labels)
