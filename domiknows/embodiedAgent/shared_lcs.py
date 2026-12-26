"""Finite cross-domain constraints. The adapters supply identities and observations."""
from dataclasses import dataclass
from domiknows.graph.logicalConstrain import andL, orL, notL, ifL
from .obligations import holds, some, every, enabled
from .binding_lcs import occurrence
from .execution_lcs import owns
from .history import sequence_allowed


_SWITCH_ALIASES = {
    **dict.fromkeys(("toggle_on", "switchon", "switch_on", "turnon"), "turn_on"),
    **dict.fromkeys(("toggle_off", "switchoff", "switch_off", "turnoff"), "turn_off"),
}


def declare_shared(rule, f):
    rule("effective_write", andL(f("declared"), notL(f("overwritten"))))
    rule("interval_covered", andL(f("declared"), f("projected"), f("start_observed"),
                                  ifL(f("bounded"), f("end_observed"))))
    rule("contact_action", orL(f("switch_on"), f("switch_off"), f("touch"), f("declared")))
    rule("authorized_resume", andL(f("authorized"), f("root"), f("skip"), f("owns")))
    rule("resume_binding", ifL(f("first"), andL(f("hand"), f("object"))), permission=True)
    rule("interval_window", andL(f("started"), orL(notL(f("bounded")), f("before_end"))))
    rule("position_proof", andL(f("prefix"), f("position"), f("resource")))
    rule("interval_member", andL(f("window"), f("identity")))
    rule("advance_witness", andL(f("prefix"), f("proof"), orL(
        andL(f("negative"), f("same_time")),
        andL(notL(f("negative")), f("match"), f("minimum_reached")))))
    rule("signed_witness", orL(andL(f("negative"), f("absent")),
                               andL(notL(f("negative")), f("present"))))
    rule("count_proven", andL(f("lower"), f("upper")))
    rule("part_evidence", andL(f("exists"), f("linked"), f("property")))
    rule("transfer_guard", ifL(f("transfer"), notL(f("prohibited"))), permission=True)
    rule("expansion_proof", andL(f("declared_steps"), f("effects"), f("agreement")))


def requires_contact(action, declared=False):
    key = _SWITCH_ALIASES.get(action, action)
    return holds("contact_action", switch_on=key == "turn_on", switch_off=key == "turn_off",
                 touch=key == "touch", declared=declared)


def can_resume(authorized, acquisition, tail, owner, needs_hand, optional=False):
    root = holds("continuation_root", pending=bool(tail), needs_hand=needs_hand, optional_target=optional)
    skip = holds("resume_pick", occupied=owner, starts_pick=acquisition, has_tail=bool(tail))
    return holds("authorized_resume", authorized=authorized, root=root, skip=skip, owns=owner)


def count_bounds(values, minimum, maximum=None):
    """Three-valued interval comparison. Unknown occurrences contribute only to the upper bound."""
    from .interval_lcs import minimum_met
    values = tuple(values)
    definite = tuple(x is True for x in values)
    possible = tuple(holds("possible_truth", refuted=x is False) for x in values)
    if holds("count_excluded", too_many=False if maximum is None else minimum_met(definite, maximum + 1),
             too_few=not minimum_met(possible, minimum)):
        return False
    if holds("count_proven", lower=minimum_met(definite, minimum),
             upper=True if maximum is None else not minimum_met(possible, maximum + 1)):
        return True
    return None


@dataclass(frozen=True)
class Clause:
    action: str
    source: str | None = None
    target: str | None = None
    start: int = 0
    stop: int | None = None
    negative: bool = False
    complete: bool = False
    minimum: int = 1
    maximum: int | None = None
    reset_on: tuple = ()

    def __post_init__(self):
        if self.start < 0 or (self.stop is not None and self.stop < self.start):
            raise ValueError("Invalid event interval")
        if self.minimum < 1 or (self.maximum is not None and self.maximum < self.minimum):
            raise ValueError("Use a negative clause for zero occurrences")
        if not isinstance(self.complete, bool) or not isinstance(self.negative, bool):
            raise ValueError("Coverage and polarity require booleans")

    def matches(self, event, after):
        from .interval_lcs import Event
        expected = Event(event.step, self.action, event.actor, event.hand,
                         event.source if self.source is None else self.source,
                         event.target if self.target is None else self.target)
        window = holds("interval_window", started=event.step >= self.start, bounded=self.stop is not None,
                       before_end=event.step < (self.stop or 0))
        match = holds("interval_member", window=window, identity=event.matches(expected))
        return holds("ordered_witness", present=match, first=after is None,
                     later=event.step > (after if after is not None else -1))

    def proof(self, events, after, size):
        # Suppressing an event projection must never turn missing data into a proof of absence.
        projections = ("event_visible", "ordered_event", "transition_commit", "history_member",
                       "interval_window", "interval_member", "ordered_witness", "event_identity",
                       "scope", "occurs")
        coverage = holds("interval_covered", declared=self.complete,
                         projected=every(enabled(name) for name in projections),
                         start_observed=self.start <= size, bounded=self.stop is not None,
                         end_observed=(self.stop or 0) <= size)
        matches = tuple(self.matches(event, after) for event in events)
        seen, absent = occurrence(((True, x) for x in matches), coverage)
        signed = holds("signed_witness", negative=self.negative, absent=absent, present=seen)
        bounds = count_bounds(matches, self.minimum, self.maximum)
        covered = holds("criterion_proof", criterion=bounds is True,
                        complete=some((self.maximum is None, coverage)))
        return holds("all", a=signed, b=some((self.negative, covered))), matches

    def extend(self, events, times):
        """Join prefix witnesses to admissible endpoints using signed LC projections."""
        from .history import history_set
        from .interval_lcs import minimum_met
        retained = frozenset()
        for event in events:
            reset = holds("reset_history", visible=True, boundary=event.action in self.reset_on)
            retained = history_set(retained, {event}, reset=reset)
        scoped = tuple(e for e in events if e in retained)
        candidates = {}
        for t, prefix in times.items():
            proof, matches = self.proof(scoped, t, len(events))
            for i, end in enumerate((t, *(e.step for e in scoped))):
                supported = holds("advance_witness", prefix=prefix, proof=proof, negative=self.negative,
                                  same_time=end == t, match=matches[i - 1] if i else False,
                                  minimum_reached=minimum_met(matches[:i], self.minimum))
                candidates[end] = some((candidates.get(end, False), supported))
        return candidates


@dataclass(frozen=True)
class SharedMonitor:
    """Optional benchmark-neutral task declarations. Intervals use local committed event offsets."""
    tracks_history = True
    paths: tuple = ()
    cycle: tuple = ()
    prefix: tuple = ()
    contacts: tuple = ()
    parts: tuple = ()
    groups: tuple = ()
    expansions: tuple = ()
    resumes: tuple = ()
    distinct: tuple = ()
    initial: tuple = ()

    def sequence(self, state, op=None):
        action = op.action if op is not None else None
        history = self.prefix + tuple(e.action for e in state.events)
        index = len(history)

        def admissible(path, resource=True):
            prefix = every(sequence_allowed(path, self.cycle, i, name) for i, name in enumerate(history))
            return holds("position_proof", prefix=prefix, position=sequence_allowed(path, self.cycle, index, action),
                         resource=resource)
        choices = [admissible(path) for path in self.paths or (None,)]
        for path, hand, obj, acquisition, consumer in self.resumes:
            # Authorization is bound at the initial state, never recomputed after release.
            authorized = can_resume(True, path[:1] == (acquisition,), path[1:],
                                    owns(self.initial, hand, obj), path[1:2] == (consumer,))
            first = next(iter(state.events), op)
            if first is not None:
                source = first.source if state.events else first.subject
                binding = holds("resume_binding", first=True, hand=first.hand == hand, object=source == obj)
                choices.append(admissible(path[1:], every((authorized, binding))))
        return some(choices)

    def operation(self, state, op):
        from domiknows.generation.grounded_facts import combined
        from .guidance import physically_possible
        facts = state.facts.positive
        rows = [self.sequence(state, op)]
        if op.action in self.contacts:
            rows.append(physically_possible(op.subject, op.hand, state, contact=requires_contact(op.action, True)))
        if op.action in self.distinct:
            same = holds("self_transfer", destination=op.destination is not None, same=op.subject == op.destination,
                         placement=op.release, push=op.action == "push", named=op.subject is not None)
            rows.append(holds("transfer_guard", transfer=True, prohibited=same))
        for part, parent, prop in self.parts:
            if op.subject == part:
                exists = holds("part_exists", parent_known=True, decomposed=("decomposed", parent) in facts,
                               part_known=True)
                rows.append(holds("part_evidence", exists=exists, linked=("part_of", part, parent) in facts,
                                  property=some((prop is None, (prop, part) in facts))))
        return (combined("affordance", rows, labels=["shared operation"] * len(rows)),)

    def postconditions(self, op, facts):
        # A primitive expansion supplies signed effects. Verify the actual successor,
        # including all intermediate writes that survive the final primitive.
        for action, steps in self.expansions:
            if action != op.action:
                continue
            writes = tuple(pair for step in steps for pair in step)
            required = [holds("effective_write", declared=True,
                              overwritten=some(other == atom for other, _ in writes[i+1:]))
                        for i, (atom, _) in enumerate(writes)]
            agreement = every(holds("expansion_agrees", declared=active, known=facts.truth(atom) is not None,
                                    same=facts.truth(atom) == sign)
                              for (atom, sign), active in zip(writes, required))
            yield holds("expansion_proof", declared_steps=bool(steps), effects=some(required),
                        agreement=agreement)

    def completion(self, state):
        from domiknows.generation.grounded_facts import combined
        events = state.events
        rows = [self.sequence(state)]
        for group in self.groups:
            times = {None: True}
            for clause in group:
                times = clause.extend(events, times)
            rows.append(holds("witness_group", conjunction=False, all_found=False,
                              any_found=some(times.values())))
        return (combined("goal_completion", rows, labels=["shared completion"] * len(rows)),)


def monitors(raw, entity, holdings, fact):
    spec = raw.get("shared_constraints")
    if not spec:
        return ()
    allowed = {"ordered_groups", "paths", "cycle", "contacts", "parts", "expansions", "resume", "distinct"}
    if set(spec) - allowed:
        raise ValueError(f"Unknown shared constraint fields: {sorted(set(spec) - allowed)}")

    def role(x):
        return None if x is None else entity(x)

    def clause(row):
        return Clause(**{**row, "reset_on": tuple(row.get("reset_on", ())),
                         "source": role(row.get("source")), "target": role(row.get("target"))})

    groups = tuple(tuple(map(clause, group)) for group in spec.get("ordered_groups", ()))
    if any(not group for group in groups):
        raise ValueError("An ordered group requires at least one clause")
    paths = tuple(tuple(path) for path in spec.get("paths", ()))
    if any(isinstance(path, str) or not path for path in spec.get("paths", ())):
        raise ValueError("A path must be a nonempty sequence of actions")
    if any(not 0 <= r["path"] < len(paths) for r in spec.get("resume", ())):
        raise ValueError("Unknown continuation path")
    resumes = tuple((paths[r["path"]], r["hand"], entity(r["source"]), r["acquisition"], r["consumer"])
                    for r in spec.get("resume", ()))

    def writes(step):
        atoms = tuple((fact(atom), sign) for key, sign in (("positive", True), ("negative", False))
                      for atom in step.get(key, ()))
        if not atoms or len(dict(atoms)) != len(atoms):
            raise ValueError("Each primitive requires unique, nonempty signed effects")
        return atoms
    return (SharedMonitor(paths, tuple(spec.get("cycle", ())), tuple(raw.get("completed_skill_prefix", ())),
                          tuple(spec.get("contacts", ())),
                          tuple((entity(r["part"]), entity(r["parent"]), r.get("property"))
                                for r in spec.get("parts", ())),
                          groups, tuple((r["action"], tuple(writes(step) for step in r["steps"]))
                                        for r in spec.get("expansions", ())),
                          resumes, tuple(spec.get("distinct", ())), holdings),)
