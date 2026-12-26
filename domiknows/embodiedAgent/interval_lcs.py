"""Shared finite event, resource and signed interval projections."""
from dataclasses import dataclass
from functools import lru_cache
from domiknows.graph.logicalConstrain import andL, orL, notL, ifL
from .obligations import holds, some, every, ownership


def declare_intervals(rule, f):
    rule("suffix_scope", andL(f("negative"), f("action")))
    rule("covered", andL(f("supplied"), f("scope_active"), f("occurrence_active"), f("identity_active")))
    rule("possible_truth", notL(f("refuted")))
    rule("count_excluded", orL(f("too_many"), f("too_few")))
    rule("domain_member", orL(notL(f("restricted")), f("typed")))
    rule("event_identity", andL(f("action"), f("actor"), f("hand"), f("source"), f("target")))
    rule("event_visible", andL(f("committed"), f("occurred")))
    rule("record_role", andL(f("visible"), f("applicable"), f("named")))
    rule("ordered_event", andL(f("visible"), orL(f("first"), f("later"))))
    rule("valid_requirement", notL(andL(f("applicable"), f("failed"))), permission=True)
    rule("transition_commit", andL(f("attempted"), f("admissible")))
    rule("resume_pick", andL(f("occupied"), f("starts_pick"), f("has_tail")))
    rule("resource_proven", orL(f("idempotent"), andL(f("known"), f("occupied"), f("matches"))))
    rule("resource_allowed", ifL(f("required"),
         ownership(orL(f("strict"), f("known")), f("proven"))), permission=True)
    rule("reset_history", andL(f("visible"), f("boundary")))
    rule("count_met", andL(f("minimum_met"), f("members_met")))
    rule("negative_context", orL(andL(f("outer"), notL(f("negation"))),
                                   andL(notL(f("outer")), f("negation"))))


def member(restricted, matches):
    return holds("domain_member", restricted=restricted, typed=some(matches))


def admissible(checks):
    return every(holds("valid_requirement", applicable=c.applicable, failed=c.satisfied is False)
                 for c in checks)


def committed(checks):
    return holds("transition_commit", attempted=True, admissible=admissible(checks))


def resource(required, known, occupied, matches, *, strict=False, idempotent=False):
    proven = holds("resource_proven", known=known, occupied=occupied, matches=matches,
                   idempotent=idempotent)
    return holds("resource_allowed", required=required, known=known, strict=strict, proven=proven)


@dataclass(frozen=True)
class Event:
    step: int
    action: str
    actor: str
    hand: str | None
    source: str | None
    target: str | None

    def matches(self, other):
        return holds("event_identity", action=self.action == other.action, actor=self.actor == other.actor,
                     hand=self.hand == other.hand, source=self.source == other.source, target=self.target == other.target)

    def visible(self, accepted, previous=None):
        from .binding_lcs import occurrence
        scoped = holds("scope", inside_interval=True, event_scope=self.action is not None, final=False)
        seen, _ = occurrence(((scoped, self.action is not None),))
        visible = holds("event_visible", committed=accepted, occurred=seen)
        return holds("ordered_event", visible=visible, first=previous is None,
                     later=previous is None or self.step > previous.step)


def project_role(visible, applicable, value):
    return {value} if holds("record_role", visible=visible, applicable=applicable, named=value is not None) else set()


@lru_cache(maxsize=64)
def _minimum_program(minimum):
    from domiknows.graph import Graph, Concept
    from domiknows.graph.logicalConstrain import atLeastL
    from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
    with Graph("skill_multiplicity") as graph:
        event = Concept(name="event")
        match = event(name="matches_skill")
        atLeastL(match("i"), limit=minimum, name="minimum_occurrences")
    return compile_predicate_constraints(graph, [PredicateBinding(match, "match", "history")])


def occurrences_met(history, skill, minimum):
    """The variable domain contains step identifiers, including repeated skills."""
    matches = tuple(x == skill for x in history)
    return holds("count_met", minimum_met=minimum_met(matches, minimum), members_met=some(matches))


def minimum_met(matches, minimum):
    from domiknows.generation.dfa.predicate_monitor import PredicateEvent
    if minimum == 0:
        return True
    if minimum == 1:
        return some(matches)
    observations = {("match", i): value for i, value in enumerate(matches)}
    event = PredicateEvent("history", observations, variable_domains={"i": tuple(range(len(matches)))})
    return _minimum_program(minimum).check(event)
