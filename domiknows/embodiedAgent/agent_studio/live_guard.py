"""Guard authorization and grounded duties for live Studio controllers."""
from dataclasses import asdict, dataclass, replace

from domiknows.guard import (ActionInstance, AT_DEADLINE, AT_END, BREACHED, MET,
                             OUTSTANDING, ObligationLedger, ObligationRegister, ObligationRule)
from domiknows.embodiedAgent.bindings import STATUS, rule_guard
from domiknows.guard.obligations import PendingChecks


def check(rule, grounding, facts, source, step):
    if any(v is not None and type(v) is not bool for v in facts.values()):
        raise ValueError("Guard observations must be Boolean or null")
    evidence = {k: (v, source) for k, v in facts.items()}
    instance = ActionInstance("safety", {"attributed": evidence}, grounding=grounding, state=step)
    decision, = rule_guard(rule).decide(instance)
    return dict(rule=rule, status=STATUS[decision.status], facts=facts,
                sources=list(decision.sources), missing=[k for k, _ in decision.missing],
                owed_by=list(decision.owed_by), grounding=grounding)


@dataclass(frozen=True)
class Duty:
    rule: str
    subject: str
    incurred_at: int
    due: int | None
    state: str = OUTSTANDING


class LiveGuard:
    def __init__(self, spec, actions, entities):
        self.config = spec.get("guard", {})
        if not isinstance(self.config, dict) or self.config.keys() - {"permissions", "obligations"}:
            raise ValueError("Expected guard permissions and obligations")
        self.permissions = self.config.get("permissions", {})
        self.rules = self.config.get("obligations", {})
        if (not isinstance(self.permissions, dict) or self.permissions.keys() - actions.keys()
                or any(v is not None and type(v) is not bool for v in self.permissions.values())
                or not isinstance(self.rules, dict)):
            raise ValueError("Invalid guard action permissions or obligations")
        for key, rule in self.rules.items():
            if (not key or not isinstance(rule, dict) or rule.keys() - {"trigger", "discharge", "within"}
                    or any(not isinstance(rule.get(k), list) or not rule[k]
                           or not set(rule[k]) <= actions.keys() for k in ("trigger", "discharge"))
                    or set(rule["trigger"]) & set(rule["discharge"])
                    or type(rule.get("within", 1)) is not int or rule.get("within", 1) < 1):
                raise ValueError(f"Invalid guard obligation {key}")
        self.subjects = {}
        for name, tokens in actions.items():
            target = tokens[-1]
            if target.startswith("obj:") and target[4:].isdigit() and int(target[4:]) < len(entities):
                target = entities[int(target[4:])]
            self.subjects[name] = target

    def checks(self, name, observation, step):
        # Distinguish an explicit denial from missing or contradictory evidence.
        permission = self.permissions.get(name, True)
        blocked = observation.get("grounding_blocks", {}).get(name)
        if blocked:
            permission = False
        checks = [check("requested_execution_permitted", {"request": name},
                        dict(proposes_execution=True, request_permits_execution=permission),
                        blocked or ("task permissions" if name in self.permissions else "task menu"), step)]
        for evidence in observation.get("guard_checks", {}).get(name, ()):
            checks.append(check(evidence["rule"], dict(evidence["grounding"], step=step),
                                evidence["facts"], evidence["source"], step))
        return checks

    def advance(self, duties, name, step):
        updated = []
        for duty in duties:
            if duty.state == OUTSTANDING:
                if name in self.rules[duty.rule]["discharge"]:
                    duty = replace(duty, state=MET)
                elif duty.due is not None and step >= duty.due:
                    duty = replace(duty, state=BREACHED)
            updated.append(duty)
        for key, rule in self.rules.items():
            if name in rule["trigger"]:
                due = step + rule["within"] if "within" in rule else None
                updated.append(Duty(key, self.subjects[name], step, due))
        return tuple(updated)

    def evidence(self, observation, step):
        """Snapshot evidence for audit. New observations always supersede it."""
        pending = PendingChecks()
        checks = {}
        for name in self.subjects:
            checks[name] = self.checks(name, observation, step)
            pending.update(name, checks[name])
        return dict(checks=checks, pending=list(pending.pending))

    def evaluate(self, checks, duties, name, step):
        projected = self.advance(duties, name, step)
        reasons = [f"{c['rule']} {c['status']}" for c in checks if c["status"] != "passed"]
        reasons.extend(f"{d.rule} deadline" for d in projected if d.state == BREACHED)
        return projected, "Guard · " + ", ".join(reasons) if reasons else ""

    def report(self, duties, program, events, history, terminal, *, trace=None):
        # A temporal duty is projected from the actual monitor, never inferred
        # from a second parser. Keep it separate from mandatory guard duties.
        state = program.automaton.start_state
        immediate = {key for key, op, _ in program.safety if op == "nextL"}
        opened = {key: ("episode", 0, None) for key in state.pending}
        temporal = []
        if trace is None:
            trace = []
            cursor = state
            for step, name in enumerate(history, 1):
                cursor = program.step(cursor, events[name])
                if cursor is None:
                    break
                trace.append((step, name, cursor, immediate))
        for step, name, target, active in trace:
            if target is None:
                break  # audit-only runs can leave the monitor
            # A nextL event can satisfy the previous duty and trigger a new one.
            renewed = immediate.intersection(active, state.pending, target.pending)
            for key in sorted((state.pending - target.pending) | renewed):
                temporal.append(Duty("temporal/" + key, *opened.pop(key), MET))
            for key in (target.pending - state.pending) | renewed:
                opened[key] = (self.subjects[name] if name else "observation", step,
                               step + 1 if key in immediate else None)
            state = target
        temporal.extend(Duty("temporal/" + key, *opened[key]) for key in sorted(opened))
        rows = [replace(d, rule="guard/" + d.rule) for d in duties] + temporal
        register = ObligationRegister([
            ObligationRule(k, ("incurred",), "confirmed", AT_DEADLINE if due else AT_END)
            for k, due in sorted({(d.rule, d.due is not None) for d in rows})
        ])
        ledger = ObligationLedger(register)
        entries = []
        for row in rows:
            met = True if row.state == MET else False if terminal or row.state == BREACHED else None
            duty = ledger.record(row.rule, dict(incurred=True, confirmed=met),
                                 subject=row.subject, incurred_at=row.incurred_at)
            entries.append(dict(asdict(duty), due=row.due))
        return dict(entries=entries, counts=ledger.report())
