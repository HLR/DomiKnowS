"""Shared DomiKnowS rules for qualitative physics and measured reflectance.

The instruction binds a comparison or rank. Grounding supplies the ordering of
all options from property tiers or measurements, never a winning option. Ties
share a tier. Missing comparisons do not disprove a choice, but prevent a
definitive verdict in the strict view of the same rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from domiknows.embodiedAgent.relations import scoped_relation
from domiknows.generation.grounded_facts import Check, RequirementObservation
from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from domiknows.generation.lc_relay import RelayedKnowledge

from .tables import (
    PHYSICS_MAX_OPTIONS, PHYSICS_PHRASES, PHYSICS_PROPERTIES, PHYSICS_REVERSED,
    PHYSICS_TASK_PHRASES,
)

DOMAIN = "physics_selection"
MEMBERSHIP = "physics__press_option_membership"


def criterion_chain(task):
    """``(label, criterion)`` in the order the instruction is read.

    ``second_fastest`` is consumed only with at least two options; ``medium`` is always consumed (an even
    option count then has no middle, so no criterion applies).
    """
    reversed_scale = task in PHYSICS_REVERSED
    chain = [(phrase, criterion) for phrase, criterion in PHYSICS_TASK_PHRASES.get(task, ())]
    chain += [("second_fastest", "rank:second"), ("medium", "rank:middle"),
              ("small", "max" if reversed_scale else "min"), ("large", "min" if reversed_scale else "max")]
    return tuple(chain)


def rank_for(criterion, task, options):
    """Zero-based ascending rank requested by a rank criterion, or None when it does not apply."""
    if criterion == "rank:second":
        return (1 if task in PHYSICS_REVERSED else options - 2) if options >= 2 else None
    if criterion == "rank:middle":
        return options // 2 if options % 2 else None
    return None


def declare_physics(rules):
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import andL, atMostL, notL, orL

    request = Concept(name="physics_request")
    option = Concept(name="physics_option")
    greater = scoped_relation("physics_greater", request, left=option, right=option)
    selected, candidate, known, threshold_for = (
        scoped_relation(name, request, option=option)
        for name in ("selected", "candidate", "known", "threshold_for"))
    criteria = {key: request(name=f"wants_{key}") for key in ("max", "min", "below", "second", "medium")}
    sizes = {k: request(name=f"option_count__{k}") for k in range(1, PHYSICS_MAX_OPTIONS + 1)}
    rules.rule(MEMBERSHIP, "affordance", lambda: selected("q", "s"), lambda: candidate("q", "s"))

    for direction, left, right in (("max", "o", "s"), ("min", "s", "o")):
        def allowed(a=left, b=right):
            return notL(greater("q", a, b))
        rules.rule(f"physics__property__{direction}", "affordance",
                   lambda d=direction: andL(criteria[d]("q"), selected("q", "s"), candidate("q", "o")),
                   allowed, lambda check=allowed: andL(known("q", "s"), known("q", "o"), check()))

    rules.rule("physics__threshold__below", "affordance",
               lambda: andL(criteria["below"]("q"), selected("q", "s"), threshold_for("q", "t")),
               lambda: orL(notL(known("q", "s")), greater("q", "t", "s")),
               lambda: andL(known("q", "s"), greater("q", "t", "s")))

    # atMostL needs a fixed integer. Share each pair of bounds across tasks.
    for label, criterion in (("second", "rank:second"), ("medium", "rank:middle")):
        for size in sizes:
            rank = rank_for(criterion, None, size)  # all scales normalized to increasing order
            if rank is None:
                continue

            def bounds(r=rank, n=size):
                return [atMostL(andL(candidate("q", "o"), greater("q", "s", "o")), limit=r),
                        atMostL(andL(candidate("q", "o"), greater("q", "o", "s")), limit=n - r - 1)]

            rules.rule(f"physics__{label}__n{size}", "affordance",
                       lambda k=label, n=size: andL(criteria[k]("q"), sizes[n]("q"), selected("q", "s")),
                       lambda counts=bounds: andL(*counts()),
                       lambda counts=bounds: andL(known("q", "s"),
                           atMostL(andL(candidate("q", "o"), notL(known("q", "o"))), limit=0), *counts()))
    concepts = [(threshold_for, "threshold_for"), (selected, "selected"), (candidate, "candidate"), (known, "known"), (greater, "greater")]
    concepts += [(concept, f"wants_{key}") for key, concept in criteria.items()]
    concepts += [(concept, f"option_count__{k}") for k, concept in sizes.items()]
    return [(concept, name, DOMAIN, "immediate") for concept, name in concepts]


def build_physics_knowledge(active=True):
    return RelayedKnowledge("vlabench_physics_knowledge", declare_physics, active=active)


def instruction_phrases(instruction):
    text = " ".join(str(instruction).lower().split())
    return tuple(phrase for phrase, words in PHYSICS_PHRASES.items() if any(word in text for word in words))


def requested_criterion(task, phrases, size):
    """Resolve phrase precedence without consulting option values or the chosen button."""
    if task not in PHYSICS_PROPERTIES:
        return None
    for label, criterion in criterion_chain(task):
        if label not in phrases or (label == "second_fastest" and size < 2):
            continue
        if label in ("small", "large") and {"small", "large"} <= set(phrases):
            continue
        return criterion
    return None


def physics_event(task, block, chosen, *, context_id="request"):
    candidates = tuple(block["candidates"])
    entities = tuple(dict.fromkeys((*candidates, chosen)))
    criterion = requested_criterion(task, block.get("phrases", ()), len(candidates))
    kind, tiers = PHYSICS_PROPERTIES.get(task, ("material", ()))
    # Higher values mean faster on the normalized friction scale. Convert
    # extrema from the original property scale along with the ordering.
    if task in PHYSICS_REVERSED:
        tiers = tuple(reversed(tiers))
        criterion = {"max": "min", "min": "max"}.get(criterion, criterion)
    order = {value: i for i, tier in enumerate(tiers) for value in tier}
    attributes = block.get("attributes") or {}
    measurements = block.get("measurements") or {}
    scores = {e: measurements.get(e) if kind == "measurement" else
              order.get((attributes.get(e) or {}).get(kind)) for e in entities}
    threshold = ("threshold", task)
    if criterion and criterion.startswith("below:"):
        scores[threshold] = order[criterion.split(":", 1)[1]]
        criterion = "below"
    criterion = {"rank:second": "second", "rank:middle": "medium"}.get(criterion, criterion)
    values = {(f"wants_{key}", context_id): key == criterion
              for key in ("max", "min", "below", "second", "medium")}
    values.update({(f"option_count__{k}", context_id): k == len(candidates)
                   for k in range(1, PHYSICS_MAX_OPTIONS + 1)})
    values["threshold_for", context_id, threshold] = criterion == "below"
    scores.setdefault(threshold, None)
    for entity in entities:
        values["selected", context_id, entity] = entity == chosen
        values["candidate", context_id, entity] = entity in candidates
        values["known", context_id, entity] = scores[entity] is not None
    for a, left in scores.items():
        for b, right in scores.items():
            values["greater", context_id, a, b] = left is not None and right is not None and left > right
    return PredicateEvent(DOMAIN, values, variable_domains={
        "q": (context_id,), "s": (chosen,), "o": candidates, "t": (threshold,)})


@dataclass
class PhysicsMonitor:
    """Requirement monitor for one QA episode: relays the physics rules on every press."""

    knowledge: RelayedKnowledge
    task: str
    block: dict
    require_decision: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    @property
    def action(self):
        return self.block.get("action", "press")

    def operation(self, state, op):
        if op.action != self.action:
            return ()
        chosen = getattr(op, self.block.get("argument", "subject"))
        if chosen not in self._cache:
            self._cache[chosen] = self._checks(chosen)
        return self._cache[chosen]

    def completion(self, state):
        return ()

    def _checks(self, chosen):
        if chosen is None:
            requirements = (RequirementObservation(MEMBERSHIP, None),)
            missing = ("selection subject",)
            return (Check("affordance", True, None, missing, requirements), Check("selection", True, None, missing, requirements))
        event = physics_event(self.task, self.block, chosen)
        relayed = [observation for _, observation in self.knowledge.relay(event)]
        criteria = [o for o in relayed if o.name != MEMBERSHIP]
        truths = [o.truth for o in relayed]
        satisfied = False if False in truths else (True if criteria and all(truths) else None)
        candidates = tuple(self.block["candidates"])
        missing = [] if criteria else ["selection criterion"]
        kind = PHYSICS_PROPERTIES.get(self.task, ("material",))[0]

        def unknown(entity):
            if kind == "measurement":
                return (self.block.get("measurements") or {}).get(entity) is None
            return ((self.block.get("attributes") or {}).get(entity) or {}).get(kind) is None
        needed = (chosen,) if any(o.name.endswith("__below") for o in criteria) else (chosen, *candidates)
        missing += [f"{self.block.get('property', 'value')} of {entity}" for entity in dict.fromkeys(needed) if unknown(entity)]
        # A missing measurement is an unknown comparison. Keep that diagnostic
        # and separately require evidence before certifying a metadata answer.
        if self.require_decision:
            relayed.append(RequirementObservation("reflection_decidable", satisfied is not None))
        requirements, missing = tuple(relayed), tuple(missing)
        return (Check("affordance", True, satisfied, missing, requirements), Check("selection", True, satisfied, missing, requirements))


_STANDALONE = []


def physics_requirement(raw, task, knowledge=None):
    """The press requirement of ``raw`` planning facts, judged by the compiled physics LCs.

    ``check(Operation("press", button))`` returns the ``selection`` diagnostic; it is meant for adapters and
    tests that examine one episode outside a decoder.
    """
    if knowledge is None:
        if not _STANDALONE:
            _STANDALONE.append(build_physics_knowledge())
        knowledge = _STANDALONE[0]
    monitor = PhysicsMonitor(knowledge, task, raw["physics_selection"])

    class _Requirement:
        @staticmethod
        def check(op):
            return monitor.operation(None, op)[-1]
    return _Requirement()
