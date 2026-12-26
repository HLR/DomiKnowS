"""Immutable, open-world planning facts and checks, independent of any benchmark.

Adapters supply action meanings. This module never guesses observations from
reference trajectories, entity names, or a desired answer.
"""
from dataclasses import dataclass, field, replace
from functools import cached_property
from math import isfinite
from typing import Mapping

FAMILIES = ("destination", "holding", "capacity", "affordance", "compatibility",
            "milestone_order", "goal_completion", "preservation")


@dataclass(frozen=True)
class FactState:
    positive: frozenset = frozenset()
    negative: frozenset = frozenset()

    def __post_init__(self):
        if self.positive & self.negative:
            raise ValueError("contradictory positive and negative planning facts")

    def truth(self, fact):
        fact = tuple(fact)
        return True if fact in self.positive else False if fact in self.negative else None

    def update(self, positive=(), negative=()):
        yes, no = frozenset(map(tuple, positive)), frozenset(map(tuple, negative))
        from domiknows.embodiedAgent.transitions import update_facts
        return FactState(*update_facts(self.positive, self.negative, yes, no))


@dataclass(frozen=True)
class GroundedState:
    facts: FactState = FactState()
    holdings: tuple = ()  # Presence of (hand, None) means known empty.
    milestones: frozenset = frozenset()
    # (action, subject, destination) of every executed operation; kept only for monitors that read history.
    performed: frozenset = frozenset()
    # Optional immutable adapter-monitor states. Empty preserves legacy/EAI semantics.
    monitor_state: tuple = ()
    compatibility_stale: bool = False
    compatibility_moved_owners: frozenset = frozenset()
    events: tuple = ()  # Ordered occurrences for monitors requesting history.


@dataclass(frozen=True)
class Operation:
    action: str
    subject: str | None = None
    destination: str | None = None
    hand: str = "right"
    grasp: bool = False
    requires_held: bool = False
    release: bool = False
    affordances: tuple = ()  # (entity, property) requirements
    writes: tuple = ()
    relation: str | None = None
    idempotent: bool = False
    preconditions: tuple = ()
    container_required: bool = False


@dataclass(frozen=True)
class RequirementObservation:
    """One observed requirement, before any logical conjunction is evaluated.

    ``truth=None`` is an unobserved fact, never evidence of satisfaction.
    Names describe supplied facts/comparisons for diagnostics, not policy.
    """

    name: str
    truth: bool | None
    inputs: tuple = ()


@dataclass(frozen=True)
class Check:
    family: str
    applicable: bool = False
    satisfied: bool | None = None
    missing: tuple = ()
    requirements: tuple[RequirementObservation, ...] = ()
    partial_evidence: bool = False

    @property
    def status(self):
        if not self.applicable:
            return "not_applicable"
        if self.satisfied is False:
            return "violated"
        if self.missing:
            return "partial" if self.partial_evidence or self.satisfied is True else "unavailable"
        return "checked" if self.satisfied is not None else "unavailable"


def observations(checks):
    values = {}
    for check in checks:
        if check.family not in FAMILIES:
            # Detailed diagnostic checks (for example numeric selection or
            # missing effects) are folded into declared LC families upstream.
            continue
        # Unknowns are disclosed separately; they are not observations of truth.
        values[check.family + "__applicable"] = check.applicable and check.satisfied is not None
        values[check.family + "__satisfied"] = check.satisfied is not False
    return values


def merged_requirements(checks):
    """Values, labels and missing reasons of monitor checks that join one declared family."""
    values, labels, missing = [], [], []
    for check in checks:
        values.extend(r.truth for r in check.requirements)
        labels.extend(r.name for r in check.requirements)
        missing.extend(check.missing)
    return values, labels, missing


def report(checks):
    rows = [{"family": c.family, "status": c.status, "missing": list(c.missing)} for c in checks]
    return {"checks": rows, "fully_grounded": not any(c.applicable and (c.satisfied is None or c.missing) for c in checks),
            "violations": sum(c.applicable and c.satisfied is False for c in checks)}


def combined(family, values, *, applicable=True, missing=(), labels=(), inputs=()):
    """Retain individual facts; aggregate status is only a diagnostic summary.

    Known false requirements violate a family. Unknown requirements remain
    disclosed as missing, even if other requirements are known true. The graph
    can enforce each retained fact directly instead of trusting this summary.
    """
    if not applicable:
        return Check(family)
    values = tuple(values)
    unknown = tuple(missing) + tuple("observation" for value in values if value is None)
    from domiknows.embodiedAgent.history import evidence
    satisfied = evidence(values, unknown)
    labels = tuple(labels)
    requirements = tuple(RequirementObservation(
        labels[index] if index < len(labels) else f"{family} requirement {index + 1}", value, tuple(inputs),
    ) for index, value in enumerate(values))
    return Check(family, applicable, satisfied, unknown, requirements,
                 partial_evidence=bool(unknown) and True in values)


@dataclass(frozen=True)
class SelectionRequirement:
    """Action-target eligibility from an explicit candidate universe and scores.

    Scores are exposed observations in one declared property/unit. No entity
    order, task name, reference answer, or geometric model supplies a score.
    """

    action: str
    candidates: tuple = ()
    scores: tuple = ()
    criterion: str | None = None
    property: str = "value"
    argument: str = "subject"
    threshold: float | None = None
    rank: int | None = None  # Zero-based ascending order statistic; ties share eligibility.

    @classmethod
    def parse(cls, raw, resolve):
        if not isinstance(raw, Mapping) or not isinstance(raw.get("action"), str) or not raw["action"]:
            raise ValueError("selection requirements need an action name")
        criterion = raw.get("criterion")
        if criterion not in (None, "min", "max", "below", "above", "rank"):
            raise ValueError("selection criterion must be min, max, below, above, or rank")
        argument = raw.get("argument", "subject")
        if argument not in ("subject", "destination"):
            raise ValueError("selection argument must be subject or destination")
        scores = raw.get("scores", {})
        if not isinstance(scores, Mapping):
            raise ValueError("selection scores must map candidates to observed numbers")
        candidates = raw.get("candidates")
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise ValueError("selection candidates must be a nonempty entity sequence")
        candidates = tuple(resolve(candidate) for candidate in candidates)
        if len(set(candidates)) != len(candidates):
            raise ValueError("duplicate selection candidate")
        rank = raw.get("rank")
        if criterion == "rank":
            if type(rank) is not int or not 0 <= rank < len(candidates):
                raise ValueError("selection rank must be a zero-based integer within the candidate universe")
        elif rank is not None:
            raise ValueError("selection rank requires the rank criterion")
        def number(value):
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("selection scores and thresholds must be finite numbers or unknown")
            try:
                converted = float(value)
            except OverflowError as error:
                raise ValueError("selection scores and thresholds must be finite numbers or unknown") from error
            if not isfinite(converted):
                raise ValueError("selection scores and thresholds must be finite numbers or unknown")
            return converted
        observed = tuple((resolve(candidate), number(value)) for candidate, value in scores.items())
        if len({candidate for candidate, _ in observed}) != len(observed):
            raise ValueError("duplicate selection score observation")
        if set(candidate for candidate, _ in observed) - set(candidates):
            raise ValueError("selection score refers to an undeclared candidate")
        return cls(raw["action"], candidates, observed, criterion, str(raw.get("property", "value")),
                   argument, number(raw.get("threshold")), rank)

    def check(self, op):
        if op.action != self.action:
            return Check("selection")
        chosen = getattr(op, self.argument)
        scores = dict(self.scores)
        value = scores.get(chosen)
        missing = []
        if not self.candidates:
            missing.append("selection candidate universe")
        if self.criterion is None:
            missing.append("selection criterion")
        if chosen is None:
            missing.append("selection " + self.argument)
        if value is None:
            missing.append(f"{self.property} of selected candidate")
        if self.candidates and chosen is not None and chosen not in self.candidates:
            return Check("selection", True, False, tuple(missing),
                         (RequirementObservation("selected entity belongs to the supplied candidate universe", False),))
        from domiknows.embodiedAgent.obligations import holds, ordered
        requirements = [RequirementObservation(
            "selected entity belongs to the supplied candidate universe",
            chosen in self.candidates if chosen is not None and self.candidates else None)]
        decision = None
        if self.criterion in ("min", "max", "rank"):
            missing.extend(f"{self.property} of {c}" for c in self.candidates if scores.get(c) is None)
            last = len(self.candidates) - 1
            index = {"min": 0, "max": last, "rank": self.rank}[self.criterion]
            if value is not None and index is not None and self.candidates:
                decision = ordered(tuple(scores.get(c) for c in self.candidates), value, index, last-index)
        elif self.criterion in ("below", "above"):
            if self.threshold is None:
                missing.append("selection threshold")
            elif value is not None:
                decision = holds("threshold", below=self.criterion == "below",
                                 less=value < self.threshold, greater=value > self.threshold)
        # A known counterexample remains decisive even with incomplete scores.
        satisfied = None if decision is True and missing else decision
        requirements.append(RequirementObservation(f"selected {self.property} satisfies {self.criterion}", satisfied))
        return Check("selection", True, satisfied, tuple(dict.fromkeys(missing)), tuple(requirements))


@dataclass(frozen=True)
class PlanningFacts:
    initial: GroundedState = GroundedState()
    properties: tuple = ()
    capacities: tuple = ()
    destinations: tuple = ()
    default_destination: str | None = None
    compatibility: tuple = ()
    goals: FactState = FactState()
    preserve: FactState = FactState()
    protected: frozenset = frozenset()
    milestones: tuple = ()
    effects: tuple = ()
    completed_skill_prefix: tuple = ()
    supplied: bool = False
    selections: tuple = ()
    reusable_entities: frozenset = frozenset()
    action_destinations: tuple = ()
    skill_cycle: tuple = ()
    required_skill_sequence: tuple = ()
    # Requirement monitors attached by an adapter after parsing. Each has ``operation(state, op)`` and
    # ``completion(state)`` returning checks: a check of a declared family joins that family's requirements
    # (its rules are compiled logical constraints); any other family is a diagnostic only.
    monitors: tuple = ()
    compatibility_stale_after: frozenset = frozenset()
    compatibility_destination_owners: tuple = ()
    strict_resources: bool = False

    def _monitor_checks(self, call):
        by_family, diagnostics = {}, []
        for monitor in self.monitors:
            for check in call(monitor):
                (by_family.setdefault(check.family, []) if check.family in FAMILIES else diagnostics).append(check)
        return by_family, diagnostics

    def destination_for(self, action, subject):
        from domiknows.embodiedAgent.binding_lcs import destination
        return destination(self._action_destination_map.get((action, subject)),
                           self._destination_map.get(subject), self.default_destination)

    @cached_property
    def _action_destination_map(self):
        return {(a, s): d for a, s, d in self.action_destinations}

    @cached_property
    def _destination_map(self):
        return dict(self.destinations)

    @classmethod
    def parse(cls, raw=None, *, entities=(), resolve=None, default_destination=None, constants=()):
        if isinstance(raw, cls):
            return raw
        if raw is not None and not isinstance(raw, Mapping):
            raise ValueError("planning_facts must be an object")
        raw = raw or {}
        known = set(entities)
        role_constants = set(constants) | set((raw.get("initial_state") or {}).get("held", ())) | set(raw.get("capacities", ()))
        def entity(value):
            if resolve is not None:
                return resolve(value)
            value = str(value)
            if value not in known:
                raise ValueError(f"planning entity {value!r} is absent from the current scene")
            return value
        def fact(value, *, template=False):
            if not isinstance(value, (tuple, list)) or not value or not isinstance(value[0], str):
                raise ValueError("a planning fact must be [predicate, entity, ...]")
            if template and any(str(arg).startswith("$") and str(arg) not in {"$subject", "$destination", "$hand"} for arg in value[1:]):
                raise ValueError("unknown effect placeholder")
            return (value[0], *(str(arg) if str(arg) in role_constants or (template and str(arg).startswith("$"))
                                 else entity(arg) for arg in value[1:]))
        def facts(value):
            value = value or {}
            return FactState(frozenset(fact(x) for x in value.get("positive", ())),
                             frozenset(fact(x) for x in value.get("negative", ())))
        initial = raw.get("initial_state") or {}
        holdings = tuple(sorted((str(hand), None if obj is None else entity(obj))
                                for hand, obj in initial.get("held", {}).items()))
        capacities = tuple(sorted((str(hand), count) for hand, count in raw.get("capacities", {}).items()))
        if any(isinstance(count, bool) or not isinstance(count, int) or count not in (0, 1) for _, count in capacities):
            raise ValueError("hand capacities must be 0 or 1")
        properties = []
        for obj, values in raw.get("entity_properties", {}).items():
            for name, value in values.items():
                if not isinstance(value, bool):
                    raise ValueError("entity capabilities must be Boolean")
                properties.append((entity(obj), str(name), value))
        compatibility = []
        for item in raw.get("compatibility", ()):
            if not isinstance(item.get("allowed"), bool):
                raise ValueError("compatibility.allowed must be Boolean")
            compatibility.append((entity(item["subject"]), entity(item["destination"]), item["allowed"]))
        if len({(s,d) for s,d,_ in compatibility}) != len(compatibility):
            raise ValueError("duplicate compatibility observation")
        milestones = []
        for item in raw.get("milestones", ()):
            milestones.append((str(item["name"]), str(item["action"]),
                               entity(item["subject"]) if item.get("subject") is not None else None,
                               entity(item["destination"]) if item.get("destination") is not None else None,
                               tuple(item.get("requires", ())), bool(item.get("required", True))))
        names = {x[0] for x in milestones}
        if len(names) != len(milestones) or any(set(x[4]) - names for x in milestones):
            raise ValueError("milestones need unique names and declared predecessors")
        completed = frozenset(initial.get("milestones", ()))
        if completed - names:
            raise ValueError("unknown completed milestone")
        from domiknows.embodiedAgent.binding_lcs import known_milestones
        known_milestones(milestones, completed)
        effects = []
        for action, effect in raw.get("effects", {}).items():
            effects.append((str(action), tuple(fact(x, template=True) for x in effect.get("positive", ())),
                            tuple(fact(x, template=True) for x in effect.get("negative", ())),
                            tuple(map(str, effect.get("release_hands", ())))))
        from domiknows.embodiedAgent.obligations import every, holds
        if not every(holds("consistent", positive=True, negative=atom in removals)
                     for _, additions, removals, _ in effects for atom in additions):
            raise ValueError("contradictory declared action effects")
        action_destinations = tuple((str(item["action"]), entity(item["subject"]), entity(item["destination"])) for item in raw.get("action_destinations", ()))
        if len({(a, s) for a, s, _ in action_destinations}) != len(action_destinations):
            raise ValueError("duplicate action-specific destination requirement")
        from domiknows.embodiedAgent.shared_lcs import monitors
        return cls(GroundedState(facts(initial), holdings, completed), tuple(sorted(properties)), capacities,
                   tuple(sorted((entity(s), entity(d)) for s,d in raw.get("destinations", {}).items())),
                   entity(default_destination) if default_destination is not None else None,
                   tuple(compatibility), facts(raw.get("goals")), facts(raw.get("preserve")),
                   frozenset(entity(x) for x in raw.get("protected_entities", ())), tuple(milestones), tuple(effects),
                   tuple(raw.get("completed_skill_prefix", ())), bool(raw) or default_destination is not None,
                   selections=tuple(SelectionRequirement.parse(item, entity) for item in raw.get("selections", ())),
                   reusable_entities=frozenset(entity(x) for x in raw.get("reusable_entities", ())),
                   action_destinations=action_destinations,
                   monitors=monitors(raw, entity, holdings, fact),
                   strict_resources=raw.get("strict_resources", False),
                   skill_cycle=tuple(raw.get("skill_cycle", ())), required_skill_sequence=tuple(raw.get("required_skill_sequence", ())))

    def completion(self, state):
        from domiknows.embodiedAgent.obligations import holds, signed
        values = [signed(state.facts, f, True) for f in self.goals.positive]
        values += [signed(state.facts, f, False) for f in self.goals.negative]
        required = [m[0] for m in self.milestones if m[5]]
        values += [holds("required_step", required=True, done=name in state.milestones) for name in required]
        labels = [f"goal fact {fact!r} holds" for fact in self.goals.positive]
        labels += [f"goal fact {fact!r} is false" for fact in self.goals.negative]
        labels += [f"required milestone {name!r} is completed" for name in required]
        extra, _ = self._monitor_checks(lambda monitor: monitor.completion(state))
        more, more_labels, missing = merged_requirements(extra.get("goal_completion", ()))
        return combined("goal_completion", values + more, applicable=bool(values or more), labels=labels + more_labels,
                        missing=missing)

    # The tuples above are immutable; their lookup tables are built once per instance, not once per operation.
    @cached_property
    def _capacity_map(self):
        return dict(self.capacities)

    @cached_property
    def _property_map(self):
        return {(s, k): v for s, k, v in self.properties}

    def capability(self, entity, name):
        return self._property_map.get((entity, name))

    @cached_property
    def _compatibility_map(self):
        return {(s, d): v for s, d, v in self.compatibility}

    @cached_property
    def _goal_and_preserved_facts(self):
        return self.goals.positive | self.goals.negative | self.preserve.positive | self.preserve.negative

    def evaluate(self, state, op, *, positive=(), negative=(), clear_relations=(), holding_fact=None,
                 revised_precondition=(), preserve_clear_facts=(), attempted_effects=False):
        """Source checks followed by symbolic effects and invariant checks."""
        from domiknows.embodiedAgent.obligations import some
        from domiknows.embodiedAgent.interval_lcs import Event, committed, resource
        holdings = dict(state.holdings)
        held = holdings.get(op.hand)
        hand_known = op.hand in holdings
        from domiknows.embodiedAgent.history import role
        from domiknows.embodiedAgent.binding_lcs import ready
        from domiknows.embodiedAgent.obligations import holds
        subject = role(op.subject, held)
        available = ready(subject, held, op.requires_held)
        if not available:
            return state, (combined("holding", [False], labels=("required subject is bound",)),)
        extra, diagnostics = self._monitor_checks(lambda monitor: monitor.operation(state, replace(op, subject=subject)))
        expected = self.destination_for(op.action, subject)
        more, more_labels, more_missing = merged_requirements(extra.get("destination", ()))
        values = [op.destination == expected] if expected is not None else ([] if more else [None])
        checks = [combined("destination", values + more, applicable=op.destination is not None,
                           labels=("destination equals the requested destination",)[:len(values)] + tuple(more_labels),
                           missing=more_missing)]
        from domiknows.embodiedAgent.transitions import decide
        holding = decide("holding", already=op.idempotent, occupied=held is not None,
                         unspecified=op.subject is None, matches=held == op.subject)
        allowed = resource(op.requires_held, hand_known, held is not None, holding,
                           strict=self.strict_resources, idempotent=op.idempotent)
        known = some((hand_known, op.idempotent, self.strict_resources))
        checks.append(combined("holding", [allowed if known else None],
                               applicable=op.requires_held, labels=("hand holds the required subject, or the action is idempotent",),
                               inputs=(("idempotent", op.idempotent), ("hand_known", hand_known),
                                       ("held_exists", held is not None), ("subject_unspecified", op.subject is None),
                                       ("held_matches_subject", held == op.subject))))
        capacity = self._capacity_map.get(op.hand)
        from domiknows.embodiedAgent.obligations import every, some, signed, resolve
        capacity_ok = holds("capacity", positive=capacity == 1, occupied=held is not None, matches=held == subject)
        checks.append(combined("capacity", [capacity_ok if capacity == 0 or
                                           (capacity is not None and hand_known) else None], applicable=op.grasp,
                               labels=("hand has capacity for this grasp",),
                               inputs=(("capacity_known", capacity is not None), ("capacity_zero", capacity == 0),
                                       ("capacity_positive", capacity is not None and capacity > 0),
                                       ("hand_known", hand_known), ("held_exists", held is not None),
                                       ("held_matches_subject", held == subject))))
        properties = self._property_map
        selections = tuple(selection.check(replace(op, subject=subject)) for selection in self.selections
                           if selection.action == op.action)
        # The compatibility summary preserves the established diagnostic API.
        # Detailed graph enforcement receives each underlying comparison below.
        capability_values = [properties.get(pair) for pair in op.affordances]
        precondition_values = [state.facts.truth(f) for f in op.preconditions]
        labels = ([f"{entity!r} has capability {capability!r}" for entity, capability in op.affordances]
                  + [f"precondition {fact!r} holds" for fact in op.preconditions])
        # The detailed holding graph intentionally tolerates unknown inputs.
        # A strict request also requires a positive resource proof as a
        # precondition, without misrepresenting an unknown slot as empty.
        if self.strict_resources and op.requires_held:
            labels.append("required resource is proven")
            precondition_values.append(allowed)
        if revised_precondition:
            labels.append("revised action preconditions hold")
            precondition_values.extend(revised_precondition)
        source_values = capability_values + precondition_values
        monitored = extra.get("affordance", ())
        summary = combined(
            "affordance", source_values + [selection.satisfied for selection in selections]
            + [check.satisfied for check in monitored],
            applicable=bool(source_values or selections or monitored),
            missing=tuple(reason for selection in (*selections, *monitored) for reason in selection.missing),
        )
        requirements = tuple(RequirementObservation(label, value) for label, value in zip(labels, source_values))
        requirements += tuple(term for selection in (*selections, *monitored) for term in selection.requirements)
        checks.append(replace(summary, requirements=requirements))
        checks.extend(selections)
        checks.extend(diagnostics)
        pairs = self._compatibility_map
        pair_fact = pairs.get((subject, op.destination))
        # The frozen-geometry adapter only supplies negative evidence for
        # structural conflicts. A positive witness can expire as space changes.
        owner = dict(self.compatibility_destination_owners).get(op.destination)
        if not holds("fresh", enabled=bool(self.compatibility_stale_after), positive=pair_fact is True,
                     stale=state.compatibility_stale, moved=owner in state.compatibility_moved_owners):
            pair_fact = None
        checks.append(combined("compatibility", [pair_fact] + ([properties.get((op.destination,"container"))] if op.container_required else []),
                               applicable=op.destination is not None,
                               labels=("subject and destination are compatible", "destination has container capability")))
        matched, enabled, done = [], [], set(state.milestones)
        for key, action, obj, dest, parents, _ in self.milestones:
            previous = key in state.milestones
            match = holds("matches_step", action=action == op.action, any_subject=obj is None,
                          subject=obj == subject, any_target=dest is None, target=dest == op.destination,
                          done=previous)
            ready = holds("predecessors", matched=match, parents_done=every(p in state.milestones for p in parents))
            if match:
                matched.append(key)
                enabled.append(ready)
            if holds("progress", done=previous, matched=match, ready=ready):
                done.add(key)
        # A repeated action may describe successive milestones. One source-state
        # event advances enabled milestones only, never their future successors.
        more, more_labels, more_missing = merged_requirements(extra.get("milestone_order", ()))
        checks.append(combined("milestone_order", ([some(enabled)] if matched else []) + more,
                               applicable=bool(matched or more), missing=more_missing,
                               labels=(("a matching milestone has its required predecessor progress",) if matched else ())
                               + tuple(more_labels)))
        yes, no = set(map(tuple, positive)), set(map(tuple, negative))
        # Functional spatial updates invalidate known/required alternative locations.
        def candidate_facts():
            return state.facts.positive | self._goal_and_preserved_facts
        candidates = candidate_facts() if clear_relations or holding_fact is not None else frozenset()
        for relation, obj in clear_relations:
            no.update(f for f in candidates if len(f) >= 2 and f[:2] == (relation, obj)
                      and decide("clear_location", alternative=True, add=f in yes, preserve=f in preserve_clear_facts))
        if decide("grasp", grasp_action=op.grasp, subject_bound=subject is not None):
            holdings[op.hand] = subject
        elif decide("release", release_action=op.release, hand_known=hand_known,
                    grasp_action=op.grasp, subject_bound=subject is not None):
            holdings[op.hand] = None
        bindings = {"$subject": subject, "$destination": op.destination, "$hand": op.hand}
        missing_effects = []
        explicit_yes, explicit_no = set(), set()
        for action, additions, removals, released in self.effects:
            if action != op.action:
                continue
            for source, target in ((additions, explicit_yes), (removals, explicit_no)):
                for f in source:
                    instantiated = tuple(bindings.get(x, x) for x in f)
                    if None in instantiated:
                        missing_effects.append("effect argument")
                    else:
                        target.add(instantiated)
            for hand in released:
                holdings[hand] = None
        yes, no = resolve(yes, no, explicit_yes, explicit_no)
        if holding_fact is not None:
            for hand, obj in holdings.items():
                old = dict(state.holdings).get(hand)
                if old is not None and old != obj:
                    no.add(holding_fact(hand, old))
                if obj is not None:
                    yes.add(holding_fact(hand, obj))
                for fact in candidates:
                    if len(fact) > 1 and fact == holding_fact(hand, fact[-1]) and fact[-1] != obj:
                        no.add(fact)
        next_facts = state.facts.update(yes, no)
        for monitor in self.monitors:
            postconditions = getattr(monitor, "postconditions", None)
            if postconditions is not None:
                for proof in postconditions(op, next_facts):
                    checks.append(combined("affordance", [proof], labels=("declared expansion effects",)))
        performed = state.performed
        events = state.events
        if any(getattr(monitor, "tracks_history", False) for monitor in self.monitors):
            from domiknows.embodiedAgent.history import action_key
            event = Event(len(events), op.action, "agent", op.hand, subject, op.destination)
            if event.visible(committed(checks), events[-1] if events else None):
                events += (event,)
                performed = performed | {action_key(event.action, event.source, event.target)}
        stale = holds("stale", previous=state.compatibility_stale,
                      invalidates=op.action in self.compatibility_stale_after)
        owners = {owner for _, owner in self.compatibility_destination_owners}
        moved_owners = frozenset(o for o in owners | state.compatibility_moved_owners
                                 if holds("moved", stale=stale, previous=o in state.compatibility_moved_owners,
                                          grasp=op.grasp, owner=subject == o))
        successor = GroundedState(next_facts, tuple(sorted(holdings.items())), frozenset(done), frozenset(performed),
                                  state.monitor_state, stale, moved_owners, events)
        for monitor in self.monitors:
            transition = getattr(monitor, "transition", None)
            if callable(transition):
                successor = transition(state, successor, replace(op, subject=subject))
        changed_subjects = {f[1] for f in yes if len(f) > 1 and state.facts.truth(f) is not True}
        changed_subjects.update(f[1] for f in no if len(f) > 1 and state.facts.truth(f) is not False)
        protected = [holds("preserved", protected=True, written=entity in op.writes,
                           changed=entity in changed_subjects) for entity in self.protected]
        protected += [signed(next_facts, f, True) for f in self.preserve.positive]
        protected += [signed(next_facts, f, False) for f in self.preserve.negative]
        if self.protected and op.requires_held and subject is None:
            missing_effects.append("unknown manipulated entity")
        checks.append(combined("preservation", protected, applicable=bool(self.protected or self.preserve.positive or self.preserve.negative),
                               missing=missing_effects,
                               labels=([f"protected entity {entity!r} is not modified" for entity in self.protected]
                                       + [f"preserved fact {fact!r} still holds" for fact in self.preserve.positive]
                                       + [f"preserved fact {fact!r} remains false" for fact in self.preserve.negative])))
        if missing_effects:
            checks.append(Check("effects", True, None, tuple(missing_effects)))
        if not committed(checks):
            # Scoring may inspect hypothetical effects for diagnostic recall.
            successor = replace(successor, performed=state.performed, events=state.events) if attempted_effects else state
        return successor, tuple(checks)
