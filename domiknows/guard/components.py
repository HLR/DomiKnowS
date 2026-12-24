"""The grounding components a guard asks, and what each is allowed to answer.

A guard decides whether the rules permit an action. The rules are compiled once; everything
else is grounding, and grounding comes from sources that differ in lifetime and in trust.
Keeping them apart is what lets a guard say which source owes an answer it did not get.

* a **descriptor** answers from the action instance itself: that this step pours, that it
  transfers into something. It restates the request and reads nothing about the world.
* a **classifier** answers from the kind of a thing. Its answer is scene independent, it is
  reviewed once, it may carry no state, and it is wrong forever if it is wrong.
* a **state monitor** answers from one instant. Its answer must name the state it was read
  at, it may never be reused at another state, and it is stale by default.
* a **history recorder** answers from what has already happened. Its answer is bound to the
  prefix of the episode, and cannot be recovered from the current state alone.
* a **filler** answers from outside: a repository that holds what no local component does. It
  carries the weakest provenance of these, so it must always name its source.
* an **instantiator** answers nothing. It reads what others answered and says a duty has been
  incurred, naming what would discharge it.
* an **obligation monitor** answers whether a duty was discharged. That is not a plain record
  of history: history says what happened, a monitor says whether what was owed happened.

A predicate names the kinds that can answer it. Usually that is one kind, and the declaration
is what makes coverage a property of a configuration rather than something discovered by
running the rules over a corpus. Some predicates name more than one, and those are worth
reading twice: a claim that a declaration and a measurement can both settle is a claim whose
two sources differ in trust and in lifetime, and the guard will accept whichever arrives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Hashable

DESCRIPTOR = "descriptor"
CLASSIFIER = "classifier"
STATE_MONITOR = "state_monitor"
HISTORY_RECORDER = "history_recorder"
FILLER = "filler"
INSTANTIATOR = "instantiator"
OBLIGATION_MONITOR = "obligation_monitor"
KINDS = (DESCRIPTOR, CLASSIFIER, STATE_MONITOR, HISTORY_RECORDER, FILLER, INSTANTIATOR,
         OBLIGATION_MONITOR)
# Only a state monitor reads an instant, and only it may bind its answer to one.
STATE_BOUND = frozenset({STATE_MONITOR})


@dataclass(frozen=True)
class Observation:
    """One grounded predicate, and where it came from."""

    value: bool
    source: str
    state: Hashable | None = None

    def __post_init__(self):
        if type(self.value) is not bool:
            raise ValueError("an observation is a Boolean; absence is the missing key")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("an observation must name its source")


class Ownership:
    """Which kinds of component can answer each predicate."""

    def __init__(self, owners: Mapping[str, object]):
        if not isinstance(owners, Mapping) or not owners:
            raise ValueError("ownership must name an owner for each predicate")
        self.owners = {}
        for predicate, kinds in owners.items():
            kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
            if (not isinstance(predicate, str) or not predicate.strip() or not kinds
                    or any(kind not in KINDS for kind in kinds)):
                raise ValueError(f"unknown owner for predicate {predicate!r}")
            self.owners[predicate] = kinds

    def __contains__(self, predicate):
        return predicate in self.owners

    def owner(self, predicate):
        """Every kind that may answer the predicate, or () when nothing owes it."""
        return self.owners.get(predicate, ())

    def shared(self):
        """Predicates more than one kind can answer, where two sources of trust meet."""
        return {name: kinds for name, kinds in self.owners.items() if len(kinds) > 1}

    def owed_by(self, kind):
        return frozenset(name for name, kinds in self.owners.items() if kind in kinds)

    def unowned(self, predicates):
        """Predicates a program needs that nothing has been made responsible for."""
        return frozenset(name for name in predicates if name not in self.owners)


class Component:
    """A source of grounded predicates of one kind.

    Subclasses implement `read`, returning a mapping from predicate key to `Observation`.
    A key is a predicate name, or a tuple of the name and its grounding entities.
    """

    kind: str = None
    provides: frozenset = frozenset()
    name: str = "component"

    def __init__(self, name=None, provides=None):
        if name is not None:
            self.name = name
        if provides is not None:
            self.provides = frozenset(provides)
        if self.kind not in KINDS:
            raise ValueError("a component must declare one of the known kinds")

    def read(self, instance):
        raise NotImplementedError

    def observe(self, instance):
        """Read the component and enforce what its kind is allowed to answer."""
        observed = self.read(instance) or {}
        if not isinstance(observed, Mapping):
            raise ValueError(f"{self.name} must return a mapping of observations")
        for key, observation in observed.items():
            predicate = key[0] if isinstance(key, tuple) else key
            if not isinstance(observation, Observation):
                raise ValueError(f"{self.name} returned something other than an observation")
            if self.provides and predicate not in self.provides:
                raise ValueError(f"{self.name} answered {predicate!r}, which it does not provide")
            if self.kind in STATE_BOUND:
                if observation.state is None:
                    raise ValueError(f"{self.name} must bind {predicate!r} to the state it read")
                if observation.state != instance.state:
                    raise ValueError(f"{self.name} answered {predicate!r} at another state")
            elif observation.state is not None:
                raise ValueError(f"{self.name} may not bind {predicate!r} to a state")
        return observed


class DescriptorReader(Component):
    kind = DESCRIPTOR
    name = "descriptor"


class Classifier(Component):
    kind = CLASSIFIER
    name = "classifier"


class StateMonitor(Component):
    kind = STATE_MONITOR
    name = "state monitor"


class HistoryRecorder(Component):
    kind = HISTORY_RECORDER
    name = "history recorder"


class Filler(Component):
    kind = FILLER
    name = "filler"


class ObligationMonitor(Component):
    kind = OBLIGATION_MONITOR
    name = "obligation monitor"


class TaxonomyReader(Component):
    """Answers predicates by reading a taxonomy's axioms for the kinds of an action's entities.

    `questions` maps a predicate name to a function of the action instance returning the
    identifiers to classify and the axiom to read, as `(axiom_name, identifiers, key)` or with
    a fourth element deriving the Boolean from the axiom's value. A question whose identifiers
    resolve to no kind is simply unanswered, which leaves the predicate for the guard to
    attribute. Subclasses differ only in where a kind comes from, which is what their component
    kind records: a classifier knows it, a filler goes and asks.
    """

    def __init__(self, taxonomy, questions, *, source, name=None):
        super().__init__(name=name, provides=frozenset(questions))
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"a {self.kind} must name the provenance of what it answers")
        self.taxonomy = taxonomy
        self.questions = dict(questions)
        self.source = source

    def kind_of(self, *identifiers):
        raise NotImplementedError

    def provenance(self, *identifiers):
        """Whose word this answer rests on, for identifiers the reader resolved."""
        return self.source

    def read(self, instance):
        answers = {}
        for predicate, question in self.questions.items():
            for axiom_name, identifiers, key, *rest in question(instance) or ():
                kind = self.kind_of(*identifiers)
                value = None if kind is None else self.taxonomy.axiom(kind, axiom_name)
                if rest and value is not None:
                    value = rest[0](value)
                if type(value) is bool:
                    answers[key] = Observation(value, self.provenance(*identifiers))
        return answers


class TaxonomyClassifier(TaxonomyReader):
    """A classifier that reads a taxonomy's axioms for the kinds it has been declared.

    `membership` maps an identifier to a kind. An identifier the membership does not name is
    not classified here, and so is left to whatever else can answer for it.
    """

    kind = CLASSIFIER

    def __init__(self, taxonomy, membership, questions, *, source, name=None):
        super().__init__(taxonomy, questions, source=source, name=name)
        unknown = {kind for kind in membership.values() if kind not in taxonomy}
        if unknown:
            raise ValueError(f"membership names kinds outside the taxonomy: {sorted(unknown)}")
        self.membership = dict(membership)

    def kind_of(self, *identifiers):
        for identifier in identifiers:
            if isinstance(identifier, str) and identifier in self.membership:
                return self.membership[identifier]
        return None


class Repository:
    """An outside source of classifications, which the guard does not control.

    A filler asks one of these for what no local declaration says. It may not know, and that
    is an answer: the predicate stays unanswered, as it was before anyone asked. What it may
    not do is widen the ontology, so a kind it returns that the taxonomy does not declare is
    refused rather than adopted.
    """

    name = "repository"

    @property
    def source(self):
        """Whose word an answer from here rests on. Named, because it is the weakest here."""
        raise NotImplementedError

    def lookup(self, *identifiers):
        """The kind this repository holds for the first identifier it recognizes, or None."""
        raise NotImplementedError


class TaxonomyFiller(TaxonomyReader):
    """A filler that asks a repository for the kind of an entity nothing here has declared.

    This is the component that turns an unlisted entity from a permanent unknown into a
    question. It asks only about identifiers `declared` does not already cover, so the local
    declaration always wins and the repository is never consulted about what is already known;
    configure the overlap deliberately, and the guard's own contradiction check becomes an
    audit of the repository against the declarations.

    Every answer is remembered for the life of the filler, so one identifier is asked once and
    cannot be answered two ways inside a run, and `asked` records what was wanted and what came
    back -- an outside answer that nothing recorded is an outside answer nobody can review.
    """

    kind = FILLER

    def __init__(self, taxonomy, repository, questions, *, declared=(), name=None):
        source = getattr(repository, "source", None)
        super().__init__(taxonomy, questions, source=source if isinstance(source, str) else "",
                         name=name or getattr(repository, "name", "repository") + " filler")
        if not callable(getattr(repository, "lookup", None)):
            raise ValueError("a filler asks a repository that can be looked up in")
        self.repository = repository
        self.declared = frozenset(declared)
        self.asked = {}

    def kind_of(self, *identifiers):
        identity = tuple(identifier for identifier in identifiers if isinstance(identifier, str))
        if not identity or any(identifier in self.declared for identifier in identity):
            return None
        if identity not in self.asked:
            kind = self.repository.lookup(*identity)
            if kind is not None and kind not in self.taxonomy:
                raise ValueError(f"{self.repository.name} answered {kind!r}, which is not a declared kind")
            self.asked[identity] = kind
        return self.asked[identity]

    def unanswered(self):
        """What was asked about and came back unknown: the questions still open."""
        return tuple(sorted(identity for identity, kind in self.asked.items() if kind is None))


def bound_evidence(occurrences, grounding, facts):
    """Expand predicate observations to the keys of a single grounded rule."""
    observed, missing = {}, []
    for name, variables in occurrences:
        key = (name, *(grounding[var] for var in variables))
        value = facts.get(name)
        if value is None:
            missing.append(key)
        elif type(value) is bool:
            observed[key] = value
        else:
            raise ValueError(f"{name}: safety observations must be Boolean or null")
    return observed, tuple(dict.fromkeys(missing))
