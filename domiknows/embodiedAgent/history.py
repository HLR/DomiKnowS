"""Finite action, evidence and prefix bindings for the shared LC program."""
from dataclasses import dataclass

from domiknows.graph.logicalConstrain import andL, orL, notL, ifL
from .obligations import some, holds


def declare_history(rule, f):
    rule("action_identity", andL(f("same_action"), f("same_arguments")))
    rule("bound_role", andL(f("same_action"), f("same_target"), f("held"), f("distinct_role")))
    rule("source_available", orL(f("selected"), notL(f("occupied"))))
    rule("use_left", orL(
        andL(f("grasp"), f("right_full")),
        andL(notL(f("grasp")), notL(f("right_match")),
             orL(f("left_match"), andL(notL(f("right_full")), f("left_full"))))))
    rule("implicit_role", andL(notL(f("supplied")), f("held")))
    rule("receipt", andL(f("placement"), f("release"), f("held_before"), f("empty_after")))
    rule("retain_receipt", notL(andL(orL(f("grasp"), f("release")), orL(f("same_hand"), f("same_object")))))
    rule("incompatible", andL(f("positive"), f("opposed")))
    rule("history_member", orL(f("observed"), andL(f("previous"), notL(f("reset")))))
    rule("prefix", andL(f("matches"), f("within")))
    rule("pattern_end", andL(f("matches"), f("last")))
    rule("can_finish", andL(f("budget"), orL(f("complete"), andL(f("matches"), f("fits")))))
    rule("sequence", andL(orL(notL(f("specified")), f("sequence_match")),
                          orL(notL(f("cyclic")), f("cycle_match"))))
    rule("continuation", ifL(f("requires_hold"), f("held")), permission=True)
    rule("empty_plan", andL(f("proven"), f("sequence_done"), f("history_met"),
                            f("length_met"), notL(f("pending"))))
    rule("goal_proven", orL(f("override"), andL(f("applicable"), f("true"), notL(f("missing")))))
    rule("evidence_false", f("counterexample"))
    rule("evidence_true", andL(f("observed"), notL(f("missing")), notL(f("counterexample"))))
    rule("unopposed", andL(f("present"), notL(f("opposite"))))


def evidence(values, missing):
    false = some(v is False for v in values)
    if holds("evidence_false", counterexample=false):
        return False
    if holds("evidence_true", observed=some(v is True for v in values),
             missing=bool(missing), counterexample=false):
        return True
    return None


def proven(check, override=False):
    return holds("goal_proven", override=override, applicable=check.applicable,
                 true=check.satisfied is True, missing=bool(check.missing))


def choose_hand(held, target, grasp=False):
    return "left" if holds("use_left", grasp=grasp, right_full=held.get("right") is not None,
                           left_full=held.get("left") is not None,
                           right_match=target is not None and held.get("right") == target,
                           left_match=target is not None and held.get("left") == target) else "right"


def role(entity, held):
    return held if holds("implicit_role", supplied=entity is not None, held=held is not None) else entity


def action_key(action, source, destination):
    return action, source, destination


@dataclass(frozen=True)
class Witness:
    name: str
    args: tuple
    source: str | None
    destination: str | None
    hand: str | None

    @classmethod
    def from_operation(cls, operation, args):
        name, source, target = action_key(operation.action, operation.subject, operation.destination)
        return cls(name, tuple(args), source, target, operation.hand)

    def matches(self, name, args):
        # A compact unary placement still names its receiver. POUR and
        # two-role goals use the resolved source and receiver in action order.
        observed = self.args
        if self.destination is not None and (self.name == "pour" or
                (self.name in {"putin", "putback"} and len(args) == 2)):
            observed = (self.source, self.destination)
        from .interval_lcs import Event
        # The goal can leave the actor and hand unspecified. Bind these to
        # the observed event and compare the explicit roles positionally.
        def signature(action, roles):
            return Event(0, action, "agent", self.hand, roles[:1], roles[1:])
        same = signature(self.name, observed).matches(signature(name, args))
        return holds("action_identity", same_action=name == self.name, same_arguments=same)


def signed_closure(positive, negative):
    """Expand explicit state exclusions without inferring truth from absence."""
    pairs = (("open", "closed"), ("closed", "open"))
    exclusions = {(other, *fact[1:]) for fact in positive for predicate, other in pairs
                  if holds("incompatible", positive=True, opposed=fact[0] == predicate)}
    return frozenset(positive), frozenset(negative | exclusions)


def receipts(previous, before, after, operation, args):
    """One relation supports both repeated placement and release acknowledgments."""
    hand, obj = operation.hand, operation.subject
    result = {(key, old) for key, old in previous
              if holds("history_member", previous=True, observed=False,
                       reset=not holds("retain_receipt", grasp=operation.grasp, release=operation.release,
                                       same_hand=key[0] == hand, same_object=old == obj))}
    if holds("receipt", placement=operation.relation is not None, release=operation.release,
             held_before=obj is not None and dict(before.holdings).get(hand) == obj,
             empty_after=dict(after.holdings).get(hand) is None):
        result.add(((hand, operation.action, tuple(args)), obj))
    return frozenset(result)


def history_set(previous, observations, *, reset=False):
    return frozenset(item for item in previous | observations
                     if holds("history_member", previous=item in previous,
                              observed=item in observations, reset=reset))


def sequence_allowed(expected, cycle, index, skill=None):
    """A missing skill binds the completion position."""
    cycle = cycle or ()
    if skill is None:
        match = index == len(expected or ())
        cyclic_match = index % (len(cycle) or 1) == 0
    else:
        match = tuple((expected or ())[index:index+1]) == (skill,) if index >= 0 else False
        cyclic_match = (cycle or (None,))[index % (len(cycle) or 1)] == skill
    return holds("sequence", specified=expected is not None, sequence_match=match,
                 cyclic=bool(cycle), cycle_match=cyclic_match)


def advance_patterns(patterns, prefixes, skill):
    following = set()
    for prefix in prefixes:
        candidate = prefix + (skill,)
        for pattern in patterns:
            match = pattern[:len(candidate)] == candidate
            if holds("prefix", matches=match, within=len(candidate) <= len(pattern)):
                end = holds("pattern_end", matches=match, last=len(candidate) == len(pattern))
                following.add(() if end else candidate)
    return tuple(sorted(following))


def can_finish(patterns, prefixes, remaining):
    return some(holds("can_finish", budget=remaining >= 0, complete=not prefix,
                      matches=pattern[:len(prefix)] == prefix and len(prefix) < len(pattern),
                      fits=len(pattern)-len(prefix) <= remaining)
                for prefix in prefixes for pattern in patterns or ((),))
