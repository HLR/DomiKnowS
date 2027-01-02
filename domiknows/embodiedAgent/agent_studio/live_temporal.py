"""Interleave confirmed action edges with changed simulator observations."""
from domiknows.embodiedAgent.temporal import compile_temporal_constraints


def sensor_facts(observation):
    """Expose named Boolean evidence, never the truthiness of arbitrary values."""
    goal = observation.get("success")
    if goal is not None and type(goal) is not bool:
        raise ValueError("Invalid observation predicate obs_goal")
    facts = {"obs_goal": goal}
    for prefix, field in (("obs_", "facts"), ("obs_witness_", "witnesses")):
        for name, value in observation.get(field, {}).items():
            key = prefix + name
            if key in facts or not key.isidentifier() or (value is not None and type(value) is not bool):
                raise ValueError(f"Invalid or duplicate observation predicate {key}")
            facts[key] = value
    return facts


class LiveTemporal:
    """The input journal is independent of the currently editable rule set."""

    def __init__(self, rules, events, keys):
        self.events = events
        self.idle = {"did_" + a: False for a in events}
        self.program = compile_temporal_constraints(rules, set(self.idle) | set(keys), generalized=True)
        self.dependencies = self.program.dependencies()
        self.sensors = set().union(*self.dependencies.values()) - self.idle.keys()
        # A proposed final action can await a sensor-only nextL result.
        # The real monitor still checks the very next relevant event.
        self.awaiting = {key for key, op, indices in self.program.patterns
                         if op in {"responseL", "eventuallyL", "untilL", "nextL", "recursL"}
                         and set(self.program.guards[indices[-1]].rules[0].predicates) <= self.sensors}
        self.monitor = self.program.automaton.start_state
        self.required = frozenset(self.program.set_names)
        self.visited = frozenset()
        self.witnesses = {}
        self.facts = {}
        self.failed = ()
        self.trace = []
        self.latest = None

    @property
    def completed(self):
        return self.required <= self.visited

    def record(self, step, name, target, active):
        self.trace.append((step, name, target, active))
        hits = self.program.memberships(target).intersection(active)
        for key in hits - self.visited:
            self.witnesses[key] = dict(step=step, action=name)
        self.visited |= hits

    def acceptance(self):
        return dict(sets=list(self.program.set_names), witnesses=dict(self.witnesses),
                    missing=sorted(self.required - self.visited), covered=self.completed)

    @property
    def missing(self):
        return sorted(k for k in self.sensors if self.facts.get(k) is None)

    @property
    def blocked(self):
        if self.failed:
            return "Observation violation · " + ", ".join(self.failed)
        if self.missing:
            return "Unknown observation · " + ", ".join(self.missing)
        return ""

    def observe(self, facts, step):
        changed = {k for k in self.facts.keys() | facts.keys()
                   if k not in self.facts or self.facts.get(k) != facts.get(k)}
        self.facts = facts
        if not changed or self.failed or self.monitor is None:
            return
        before = self.monitor
        target, failed, active = self.program.observe(before, {**self.idle, **facts}, changed)
        self.failed = failed
        if active and not failed:
            self.monitor = target
            self.record(step, None, target, active)
        self.latest = dict(step=step, changed=sorted(changed), active=sorted(active),
                           before=sorted(before.pending), after=sorted(self.monitor.pending),
                           owed_before=sorted(before.owed), owed_after=sorted(self.monitor.owed),
                           failed=list(failed))

    def action(self, name, step, *, strict=False):
        if self.monitor is None:
            return
        values = {**self.events[name], **self.facts}
        if strict and self.blocked:
            raise ValueError(self.blocked)
        target = self.program.step(self.monitor, values)
        if target is None and strict:
            failed = ", ".join(self.program.violations(self.monitor, values))
            raise ValueError(f"{failed} rejects confirmed step {step} ({name})")
        self.monitor = target
        if target is not None:
            self.record(step, name, target, self.dependencies.keys())

    def replay(self, history, journal, *, condition=None):
        """Yield each pre-action state and the final state for DFA/HMM reconstruction."""
        offset = 0
        for step in range(len(history) + 1):
            while offset < len(journal) and journal[offset]["at"] == step:
                facts = journal[offset]["facts"]
                if any(not k.startswith("obs_") or (v is not None and type(v) is not bool)
                       for k, v in facts.items()):
                    raise ValueError("Invalid sensor journal")
                if condition is not None:
                    condition(self.facts, facts)
                self.observe(facts, step)
                offset += 1
            yield step
            if step < len(history):
                self.action(history[step], step + 1, strict=True)
        if offset != len(journal):
            raise ValueError("Invalid observation order")
