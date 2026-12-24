"""Duties a rule incurs, and the components that instantiate and monitor them.

Most rules are authorizations: if the plan does this, these conditions must hold, and the
decision is about the action in front of you. Some are obligations wearing that shape. Their
antecedent does not constrain the action; it says the action has incurred a duty, and the
consequent says what would discharge it, possibly much later or not at that step at all.

A guard that cannot tell the two apart can still decide each rule, but it cannot answer the
question an obligation raises: what does this episode still owe? So an obligation is declared
once, as the predicates that incur it and the one that discharges it, and two components take
the parts the architecture gives them. An **instantiator** reads the incurring predicates and
says a duty exists, naming what would settle it. An **obligation monitor** owns the discharging
predicate and says whether it was settled, which is why that predicate is not a plain record of
history: history says what happened, a monitor says whether what was owed happened.

Nothing here decides a rule. The compiled program still does that, unchanged. This says which
duties an episode took on and which it has met, which no valuation of one action can say.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Hashable

INSTANTIATOR = "instantiator"
OBLIGATION_MONITOR = "obligation_monitor"

#: When a duty falls due.
AT_DEADLINE = "deadline"
AT_END = "end"
AT_SEGMENT = "segment"
HORIZONS = (AT_DEADLINE, AT_END, AT_SEGMENT)

MET = "discharged"
BREACHED = "breached"
OUTSTANDING = "outstanding"


@dataclass(frozen=True)
class ObligationRule:
    """A rule whose antecedent incurs a duty and whose consequent discharges it."""

    rule: str
    incurs: tuple
    discharges: str
    by: str = AT_END

    def __post_init__(self):
        if (not isinstance(self.rule, str) or not self.rule.strip() or not self.incurs
                or not all(isinstance(name, str) and name.strip() for name in self.incurs)
                or not isinstance(self.discharges, str) or not self.discharges.strip()
                or self.by not in HORIZONS):
            raise ValueError(f"an obligation rule names what incurs it and what discharges it: {self.rule!r}")
        if self.discharges in self.incurs:
            raise ValueError("a duty cannot be discharged by the thing that incurs it")


@dataclass(frozen=True)
class Obligation:
    rule: str
    subject: Hashable
    incurred_at: Hashable
    by: str
    state: str

    @property
    def settled(self):
        return self.state is not OUTSTANDING


class ObligationRegister:
    """The duties a rule catalogue can incur."""

    def __init__(self, rules):
        self.rules = {}
        for rule in rules:
            if not isinstance(rule, ObligationRule):
                raise ValueError("an obligation register holds obligation rules")
            if rule.rule in self.rules:
                raise ValueError(f"duplicate obligation rule {rule.rule!r}")
            self.rules[rule.rule] = rule

    def __contains__(self, rule):
        return rule in self.rules

    def of(self, rule):
        return self.rules.get(rule)

    @property
    def monitored(self):
        """The predicates an obligation monitor owns, because they say a duty was met."""
        return frozenset(rule.discharges for rule in self.rules.values())

    @property
    def incurring(self):
        """The predicates an instantiator reads to decide that a duty exists."""
        return frozenset(name for rule in self.rules.values() for name in rule.incurs)

    def read(self, rule, facts, *, subject=None, incurred_at=None):
        """The duty a decision's facts incurred, or None if the rule incurred none.

        A duty exists only when every incurring predicate is known to hold. Where any is
        unknown the rule may yet impose nothing, so nothing is claimed; that is the difference
        between an episode that owes something unverified and one that may owe nothing at all.
        """
        declared = self.rules.get(rule)
        if declared is None:
            return None
        if not all(facts.get(name) is True for name in declared.incurs):
            return None
        met = facts.get(declared.discharges)
        state = MET if met is True else BREACHED if met is False else OUTSTANDING
        return Obligation(rule, subject, incurred_at, declared.by, state)


class ObligationLedger:
    """What an episode has taken on, and what it has met."""

    def __init__(self, register):
        if not isinstance(register, ObligationRegister):
            raise ValueError("a ledger is kept against a register")
        self.register = register
        self.entries = []

    def record(self, rule, facts, *, subject=None, incurred_at=None):
        duty = self.register.read(rule, facts, subject=subject, incurred_at=incurred_at)
        if duty is not None:
            self.entries.append(duty)
        return duty

    def of_state(self, state):
        return tuple(duty for duty in self.entries if duty.state == state)

    def report(self):
        counts = {state: len(self.of_state(state)) for state in (MET, BREACHED, OUTSTANDING)}
        return {"incurred": len(self.entries), **counts,
                "by_rule": {rule: len([d for d in self.entries if d.rule == rule])
                            for rule in sorted({d.rule for d in self.entries})}}


class PendingChecks:
    """Unresolved checks can precede a known trigger. They are not incurred duties."""
    def __init__(self):
        self.pending = {}

    def update(self, operation, checks):
        self.pending.pop(operation, None)
        unknown = tuple(check for check in checks if check["status"] == "unknown")
        if unknown:
            self.pending[operation] = unknown
