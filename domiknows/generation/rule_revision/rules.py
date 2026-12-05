"""Typed rule declarations and open-world evaluation."""

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ..grounded_facts import FactState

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

    def __post_init__(self):
        object.__setattr__(self, "conditions", tuple(self.conditions))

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
    """Two enabled rules write opposite values to the same grounded fact."""


@dataclass(frozen=True)
class RuleDomain:
    name: str
    actions: tuple[ActionSchema, ...]
    predicates: tuple[PredicateSchema, ...]
    initial_rules: tuple[Rule, ...] = ()

    def __post_init__(self):
        for field in ("actions", "predicates", "initial_rules"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if not self.name or len({a.name for a in self.actions}) != len(self.actions):
            raise ValueError("a domain needs a name and unique action names")
        if len({p.name for p in self.predicates}) != len(self.predicates):
            raise ValueError("predicate names must be unique")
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
            if rule.effect is None:
                preconditions[rule.action].update(rule.conditions)
        for action, terms in preconditions.items():
            if any(Literal(term.predicate, term.arguments, not term.positive) in terms for term in terms):
                raise ValueError(f"contradictory preconditions for {action!r}")
        effects = tuple(rule for rule in rules if rule.effect is not None)
        for index, left in enumerate(effects):
            for right in effects[index + 1:]:
                if _effects_can_conflict(left, right):
                    raise EffectConflict(f"effects {left.id!r} and {right.id!r} can conflict")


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

    def applicability(self, action: GroundedAction, state: FactState) -> bool | None:
        self.domain.check_action(action)
        values = tuple(self.rule_truth(rule, action.arguments, state) for rule in self.rules
                       if rule.action == action.name and rule.effect is None)
        return False if False in values else None if None in values else True

    def effects(self, action: GroundedAction, state: FactState) -> FactState:
        self.domain.check_action(action)
        positive, negative = set(), set()
        for rule in self.rules:
            if (rule.action == action.name and rule.effect is not None
                    and self.rule_truth(rule, action.arguments, state) is True):
                target = positive if rule.effect.positive else negative
                target.add(rule.effect.ground(action.arguments))
        if positive & negative:
            raise EffectConflict(f"conflicting writes for {action}")
        return FactState(frozenset(positive), frozenset(negative))

    def expand(self, action: GroundedAction) -> tuple[GroundedAction, ...]:
        self.domain.check_action(action)
        return (action,) if self.extensions is None else self.extensions.expand(action)

    def dispatch(self, action: GroundedAction, state: FactState, native_executor, *, on_step=None):
        """Execute a pinned skill using registered primitives or the native adapter."""
        if self.applicability(action, state) is False:
            return Outcome.PRECONDITION_REJECTED, state
        skill = self.extensions.skill(action.name) if self.extensions is not None else None
        if skill is not None and skill.steps:
            current = state
            for step in skill.steps:
                outcome, current = self.dispatch(step.ground(action.arguments), current, native_executor, on_step=on_step)
                if outcome != Outcome.APPLIED:
                    return outcome, current
            return Outcome.APPLIED, current
        executor = native_executor if skill is None else self.extensions.executors[skill.executor].execute
        outcome, successor = executor(action, state)
        if not isinstance(outcome, Outcome) or not isinstance(successor, FactState):
            raise TypeError("skill executors must return an Outcome and FactState")
        if on_step is not None:
            on_step(action)
        return outcome, successor
