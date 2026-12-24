"""A guard: compiled rules, grounding components, and a decision that says who owes what.

The rules are compiled once and only check a valuation. Everything a valuation needs comes
from components, each of one kind, each owing a declared set of predicates. So when a rule
cannot be decided, the guard does not report a bare unknown: it names the predicates that
were not answered and the kind of component that owes each. An undetermined decision is a
question addressed to a component, not a verdict.

Two things are decided before the rules are consulted. An instance the world model does not
describe is rejected at the interface rather than passed to the reasoner, because a rule
about an entity that is not there has nothing to say. And a configuration that attaches no
component of a kind some rule needs can never decide that rule, which `coverage` reports
without running anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from typing import Hashable

from ..generation.dfa.predicate_monitor import PredicateConstraintProgram, PredicateEvent
from ..generation.dfa.semantic import MissingSemanticBinding
from .components import KINDS, Component, Observation, Ownership

SATISFIED = "satisfied"
VIOLATED = "violated"
UNDETERMINED = "undetermined"


def atoms(expression):
    """Every predicate occurrence in a compiled expression, as (name,) or (name, variables)."""
    operator, *children = expression
    if operator == "predicate":
        yield tuple(children)
    else:
        for child in children:
            yield from atoms(child)


@dataclass(frozen=True)
class ActionInstance:
    """What the application asks about: an action, its arguments, and when it happens.

    `grounding` binds the rules' variables to the entities this instance selects. A rule
    whose variables it does not bind is not about this instance and is not decided.
    """

    domain: str
    descriptor: Mapping = field(default_factory=dict)
    state: Hashable | None = None
    phase: str = "immediate"
    grounding: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("an action instance belongs to a named domain")
        if not isinstance(self.descriptor, Mapping):
            raise ValueError("an action instance is described by a mapping")


@dataclass(frozen=True)
class Decision:
    rule: str
    status: str
    missing: tuple = ()
    sources: tuple = ()

    @property
    def owed_by(self):
        return tuple(sorted({kind for _, kinds in self.missing for kind in kinds}))


class RequestRejected(ValueError):
    """The action instance does not describe an action in this world."""


class Guard:
    def __init__(self, program, ownership, components=(), *, admits=None, name="guard",
                 completion_limit=10):
        if not isinstance(program, PredicateConstraintProgram):
            raise ValueError("a guard decides with a compiled constraint program")
        if not isinstance(ownership, Ownership):
            raise ValueError("a guard needs a declaration of who owes each predicate")
        self.program = program
        self.ownership = ownership
        self.name = name
        self.admits = admits
        self.completion_limit = completion_limit
        self.components = tuple(components)
        for component in self.components:
            if not isinstance(component, Component):
                raise ValueError("a guard is given components")
            foreign = {name for name in component.provides
                       if ownership.owner(name) and component.kind not in ownership.owner(name)}
            if foreign:
                raise ValueError(f"{component.name} answers {sorted(foreign)}, owed by another kind")
        self.attached = frozenset(component.kind for component in self.components)

    @property
    def predicates(self):
        return frozenset(name for rule in self.program.rules for name in rule.predicates)

    def unowned(self):
        """Predicates the rules need that no kind of component has been made to owe."""
        return self.ownership.unowned(self.predicates)

    def coverage(self):
        """Per rule, the component kinds it needs and whether this guard has them.

        Nothing is run: a rule whose predicates are owed by a kind no component supplies can
        never be decided by this configuration, however many episodes are audited.
        """
        provided = frozenset(name for component in self.components for name in component.provides)
        rows = []
        for rule in self.program.rules:
            needs = {kind for name in rule.predicates for kind in self.ownership.owner(name)}
            unowned = tuple(sorted(self.ownership.unowned(rule.predicates)))
            unanswerable = tuple(sorted(name for name in rule.predicates
                                        if name not in provided and name not in unowned))
            rows.append({"rule": rule.name, "domain": rule.domain, "phase": rule.phase,
                         "needs": tuple(sorted(needs)),
                         # A predicate several kinds can answer is missing only when none is here.
                         "missing_kinds": tuple(sorted(
                             kind for name in rule.predicates for kind in self.ownership.owner(name)
                             if not set(self.ownership.owner(name)) & self.attached)),
                         "unowned": unowned, "unprovided": unanswerable,
                         "decidable": not unowned and not unanswerable})
        return tuple(rows)

    def ground(self, instance):
        """Ask every component, and keep what each is allowed to answer."""
        values, sources = {}, {}
        for component in self.components:
            for key, observation in component.observe(instance).items():
                if key in values and values[key] != observation.value:
                    raise ValueError(f"{component.name} contradicts an earlier observation of {key!r}")
                values[key] = observation.value
                sources.setdefault(key, []).append(observation.source)
        return values, {key: tuple(dict.fromkeys(value)) for key, value in sources.items()}

    def _keys(self, rule, instance, values):
        """The grounded keys this rule reads, split into what was answered and what was not."""
        grounding = instance.grounding or {}
        if set(rule.variables) - grounding.keys():
            return None, None, None
        domains = {name: (grounding[name],) for name in rule.variables}
        observed, missing = {}, []
        for atom in dict.fromkeys(atoms(rule.expression)):
            name = atom[0]
            key = name if len(atom) == 1 else (name, *(grounding[variable] for variable in atom[1]))
            if name in values:
                observed[key] = values[name]
            elif (key, name) not in missing:
                missing.append((key, name))
        return observed, tuple(missing), domains

    def _settled(self, rule, observed, missing, domains, instance):
        """The verdict if every completion of the unanswered keys agrees.

        A conjunct that is already false decides a rule whatever the rest turn out to be, so an
        unanswered predicate is not by itself an unknown verdict.
        """
        if len(missing) > self.completion_limit:
            return None
        single = PredicateConstraintProgram((rule,), (), self.program.max_groundings)
        return partial_verdict(single, observed, [key for key, _ in missing], domains,
                               instance.domain, instance.phase)

    def decide(self, instance):
        """Decide every rule of this domain and phase whose variables the instance binds.

        `missing` records what no component answered, whether or not the answers that did
        arrive already settle the rule.
        """
        if not isinstance(instance, ActionInstance):
            raise ValueError("a guard decides about an action instance")
        if self.admits is not None:
            reason = self.admits(instance)
            if reason:
                raise RequestRejected(reason)
        values, sources = self.ground(instance)
        decisions = []
        for rule in self.program.rules:
            if rule.domain != instance.domain or rule.phase != instance.phase:
                continue
            observed, missing, domains = self._keys(rule, instance, values)
            if observed is None:
                continue
            unanswered = tuple((name, self.ownership.owner(name)) for _, name in missing)
            used = tuple(dict.fromkeys(source for key, names in sources.items() for source in names
                                       if (key[0] if isinstance(key, tuple) else key) in rule.predicates))
            held = self._settled(rule, observed, missing, domains, instance)
            status = UNDETERMINED if held is None else (SATISFIED if held else VIOLATED)
            decisions.append(Decision(rule.name, status, unanswered, used))
        return tuple(decisions)


def partial_verdict(program, observed, missing, domains, domain, phase="immediate"):
    """True or False for a forced verdict, None if more evidence is needed."""
    missing = tuple(dict.fromkeys(missing))
    verdicts = set()
    for bits in product((False, True), repeat=len(missing)):
        values = {**observed, **dict(zip(missing, bits))}
        try:
            verdicts.add(program.check(PredicateEvent(domain, values, phase, variable_domains=domains or None)))
        except MissingSemanticBinding:
            return None
        if len(verdicts) > 1:
            return None
    return verdicts.pop()
