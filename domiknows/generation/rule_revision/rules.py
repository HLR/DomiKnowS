"""Typed rule declarations and open-world evaluation."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

from ..grounded_facts import FactState
from .certainty import checked_certainty

if TYPE_CHECKING:
    from .extensions import ExtensionState


@dataclass(frozen=True)
class ActionSchema:
    name: str
    parameter_types: tuple[str, ...]
    revisable: bool = True

    def __post_init__(self):
        object.__setattr__(self, "parameter_types", tuple(self.parameter_types))


@dataclass(frozen=True)
class PredicateSchema:
    name: str
    argument_types: tuple[str, ...]
    writable: bool = True

    def __post_init__(self):
        object.__setattr__(self, "argument_types", tuple(self.argument_types))


@dataclass(frozen=True, order=True)
class Literal:
    """A signed predicate whose arguments are zero-based action slots."""

    predicate: str
    arguments: tuple[int, ...]
    positive: bool = True

    def __post_init__(self):
        object.__setattr__(self, "arguments", tuple(self.arguments))
        if not self.predicate or type(self.positive) is not bool:
            raise ValueError("literal requires a predicate and a Boolean sign")

    def ground(self, args):
        return (self.predicate, *(args[index] for index in self.arguments))

    def truth(self, args, state):
        value = state.truth(self.ground(args))
        return None if value is None else value == self.positive


@dataclass(frozen=True)
class Rule:
    id: str
    action: str
    conditions: tuple[Literal, ...] = ()
    effect: Literal | None = None
    revisable: bool = False
    p: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "conditions", tuple(self.conditions))
        object.__setattr__(self, "p", checked_certainty(self.p))

    def evaluate(self, args, state):
        values = tuple(literal.truth(args, state) for literal in self.conditions)
        return False if False in values else None if None in values else True


@dataclass(frozen=True)
class GroundedAction:
    name: str
    arguments: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "arguments", tuple(self.arguments))


class Outcome(StrEnum):
    APPLIED = "applied"
    PRECONDITION_REJECTED = "precondition_rejected"
    OTHER_FAILURE = "other_failure"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TransitionEvidence:
    episode_id: str
    step_id: int
    action: GroundedAction
    before: FactState
    after: FactState
    outcome: Outcome
    provenance: str
    observed: bool = True

    @property
    def id(self):
        return self.episode_id, self.step_id


class EffectConflict(ValueError):
    """Opposite effect proposals cannot be resolved for a grounded action."""


@dataclass(frozen=True)
class EffectResolution:
    writes: FactState
    unknown: frozenset
    conflicts: frozenset


@dataclass(frozen=True)
class RuleDomain:
    name: str
    actions: tuple[ActionSchema, ...]
    predicates: tuple[PredicateSchema, ...]
    initial_rules: tuple[Rule, ...] = ()
    weighted_regression_budget: float = 0.25

    def __post_init__(self):
        for field in ("actions", "predicates", "initial_rules"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if not self.name or len({a.name for a in self.actions}) != len(self.actions):
            raise ValueError("a domain needs a name and unique action names")
        if len({p.name for p in self.predicates}) != len(self.predicates):
            raise ValueError("predicate names must be unique")
        budget = self.weighted_regression_budget
        if isinstance(budget, bool) or not isinstance(budget, Real) or not isfinite(budget) or budget < 0:
            raise ValueError("weighted regression budget must be finite and nonnegative")
        self.check_rules(self.initial_rules)

    def action(self, name):
        for action in self.actions:
            if action.name == name:
                return action
        raise ValueError(f"unknown action {name!r}")

    def check_action(self, action):
        schema = self.action(action.name)
        if len(action.arguments) != len(schema.parameter_types) or any(
            not isinstance(value, str) or not value for value in action.arguments
        ):
            raise ValueError(f"invalid arguments for {action.name!r}")
        return schema

    def check_rules(self, rules):
        if len({rule.id for rule in rules}) != len(rules):
            raise ValueError("rule IDs must be unique")
        predicates = {predicate.name: predicate for predicate in self.predicates}
        preconditions = {action.name: set() for action in self.actions}
        for rule in rules:
            action = self.action(rule.action)
            if not rule.id or (rule.effect is None and not rule.conditions):
                raise ValueError("rules need an ID and preconditions or an effect")
            if len(set(rule.conditions)) != len(rule.conditions):
                raise ValueError(f"duplicate conditions in {rule.id!r}")
            if any(Literal(term.predicate, term.arguments, not term.positive) in rule.conditions
                   for term in rule.conditions):
                raise ValueError(f"contradictory conditions in {rule.id!r}")
            literals = rule.conditions + ((rule.effect,) if rule.effect is not None else ())
            for literal in literals:
                predicate = predicates.get(literal.predicate)
                if predicate is None or any(type(i) is not int or not 0 <= i < len(action.parameter_types)
                                            for i in literal.arguments):
                    raise ValueError(f"unknown predicate or action argument in {rule.id!r}")
                if tuple(action.parameter_types[i] for i in literal.arguments) != predicate.argument_types:
                    raise ValueError(f"incompatible predicate signature in {rule.id!r}")
            if rule.effect is not None and not predicates[rule.effect.predicate].writable:
                raise ValueError(f"predicate {rule.effect.predicate!r} is read-only")
            if rule.effect is None and (not rule.revisable or not action.revisable):
                preconditions[rule.action].update(rule.conditions)
        for action, terms in preconditions.items():
            if any(Literal(term.predicate, term.arguments, not term.positive) in terms for term in terms):
                raise ValueError(f"contradictory protected preconditions for {action!r}")
        effects = tuple(rule for rule in rules if rule.effect is not None
                        and (not rule.revisable or not self.action(rule.action).revisable))
        for index, left in enumerate(effects):
            for right in effects[index + 1:]:
                if _effects_can_conflict(left, right):
                    raise EffectConflict(f"protected effects {left.id!r} and {right.id!r} can conflict")


def _effects_can_conflict(left, right):
    if (left.action != right.action or left.effect.predicate != right.effect.predicate
            or left.effect.positive == right.effect.positive):
        return False
    # Unify the two effect targets. Opposite guards make the overlap impossible.
    aliases = {}

    def root(slot):
        while slot in aliases:
            slot = aliases[slot]
        return slot

    for a, b in zip(left.effect.arguments, right.effect.arguments):
        a, b = root(a), root(b)
        if a != b:
            aliases[a] = b
    guards = {(term.predicate, tuple(map(root, term.arguments)), term.positive)
              for term in (*left.conditions, *right.conditions)}
    return all((name, args, not sign) not in guards for name, args, sign in guards)


@dataclass(frozen=True)
class RuleSet:
    domain: RuleDomain
    version: int
    rules: tuple[Rule, ...]
    extensions: "ExtensionState | None" = None

    def __post_init__(self):
        object.__setattr__(self, "rules", tuple(self.rules))
        self.domain.check_rules(self.rules)

    def fact_truth(self, fact, state):
        return state.truth(fact) if self.extensions is None else self.extensions.truth(fact, state)

    def rule_truth(self, rule, args, state):
        if self.extensions is None or not self.extensions.predicates:
            return rule.evaluate(args, state)
        values = tuple(self.fact_truth(term.ground(args), state) for term in rule.conditions)
        signed = tuple(None if value is None else value == term.positive
                       for term, value in zip(rule.conditions, values))
        return False if False in signed else None if None in signed else True

    def protected(self, rule):
        return (not rule.revisable or not self.domain.action(rule.action).revisable
                or self.extensions is not None and rule.id in self.extensions.protected_ids)

    def priority(self, rule):
        return (1, 1.0) if self.protected(rule) else (0, rule.p)

    def needs_conflict_replay(self, rule, revised):
        """Detect a possible change of winner before observing particular scenes."""
        def ordering(left, right):
            return (left > right) - (left < right)

        for other in self.rules:
            if (rule.id == other.id or rule.action != other.action
                    or (rule.effect is None) != (other.effect is None)):
                continue
            opposite = (_effects_can_conflict(rule, other) if rule.effect is not None else any(
                left.predicate == right.predicate and left.positive != right.positive
                for left in rule.conditions for right in other.conditions
            ))
            if opposite and ordering(self.priority(rule), self.priority(other)) != ordering(
                    self.priority(revised), self.priority(other)):
                return True
        return False

    def applicability(self, action: GroundedAction, state: FactState) -> bool | None:
        self.domain.check_action(action)
        requirements = {}
        for rule in self.rules:
            if rule.action != action.name or rule.effect is not None:
                continue
            for literal in rule.conditions:
                choices = requirements.setdefault(literal.ground(action.arguments), {})
                priority = self.priority(rule)
                choices[literal.positive] = max(choices.get(literal.positive, priority), priority)
        values = []
        for fact, choices in requirements.items():
            if len(choices) == 2 and choices[True] == choices[False]:
                return False
            sign = max(choices, key=choices.get)
            truth = self.fact_truth(fact, state)
            values.append(None if truth is None else truth == sign)
        return False if False in values else None if None in values else True

    def resolve_effects(self, action: GroundedAction, state: FactState) -> EffectResolution:
        self.domain.check_action(action)
        candidates = {}
        for rule in self.rules:
            if rule.action != action.name or rule.effect is None:
                continue
            guard = self.rule_truth(rule, action.arguments, state)
            if guard is not False:
                candidates.setdefault(rule.effect.ground(action.arguments), []).append(
                    (self.priority(rule), rule.effect.positive, guard))
        positive, negative, unknown, conflicts = set(), set(), set(), set()
        for fact, choices in candidates.items():
            enabled = [(priority, sign) for priority, sign, guard in choices if guard is True]
            if not enabled:
                unknown.add(fact)
                continue
            rank, sign = max(enabled)
            if any(other != sign and priority >= rank for priority, other, _ in choices):
                conflicts.add(fact)
                if any(other != sign and priority >= rank and guard is None for priority, other, guard in choices):
                    unknown.add(fact)
                continue
            (positive if sign else negative).add(fact)
        return EffectResolution(FactState(frozenset(positive), frozenset(negative)),
                                frozenset(unknown), frozenset(conflicts))

    def effects(self, action: GroundedAction, state: FactState) -> FactState:
        resolution = self.resolve_effects(action, state)
        if resolution.conflicts:
            raise EffectConflict(f"unresolved writes for {action}: {sorted(resolution.conflicts)}")
        return resolution.writes

    def expand(self, action: GroundedAction) -> tuple[GroundedAction, ...]:
        self.domain.check_action(action)
        return (action,) if self.extensions is None else self.extensions.expand(action)

    def dispatch(self, action: GroundedAction, state: FactState, native_executor, *, on_step=None):
        """Execute a pinned skill using registered primitives or the native adapter."""
        resolution = self.resolve_effects(action, state)
        if self.applicability(action, state) is False or resolution.conflicts:
            return Outcome.PRECONDITION_REJECTED, state
        skill = self.extensions.skill(action.name) if self.extensions is not None else None
        if skill is not None and skill.steps:
            current = state
            for step in skill.steps:
                outcome, current = self.dispatch(step.ground(action.arguments), current, native_executor, on_step=on_step)
                if outcome != Outcome.APPLIED:
                    return outcome, current
            outcome, successor = Outcome.APPLIED, current
        else:
            executor = native_executor if skill is None else self.extensions.executors[skill.executor].execute
            outcome, successor = executor(action, state)
            if not isinstance(outcome, Outcome) or not isinstance(successor, FactState):
                raise TypeError("skill executors must return an Outcome and FactState")
            if on_step is not None:
                on_step(action)
        if outcome is Outcome.APPLIED and (successor.negative & resolution.writes.positive
                                          or successor.positive & resolution.writes.negative):
            return Outcome.OTHER_FAILURE, successor
        return outcome, successor
