"""Bindings for the benchmark articulation rules managed by rule revision."""

from dataclasses import replace

from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import (
    ActionSchema, GroundedAction, Literal, PredicateSchema, Rule, RuleDomain,
    RuleSet, TransitionEvidence,
)
from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS


def _articulation_domain(name, opening, closing, closing_capability):
    target = ("entity",)
    return RuleDomain(
        name,
        (ActionSchema(opening, target), ActionSchema(closing, target)),
        (PredicateSchema("open", target), PredicateSchema("closed", target, writable=False),
         PredicateSchema("locked", target, writable=False),
         PredicateSchema("openable", target, writable=False),
         PredicateSchema("closeable", target, writable=False)),
        (Rule(f"{opening}:capability", opening, (Literal("openable", (0,)),), revisable=True),
         Rule(f"{closing}:capability", closing, (Literal(closing_capability, (0,)),), revisable=True),
         Rule(f"{opening}:open", opening, effect=Literal("open", (0,)), revisable=True),
         Rule(f"{closing}:open", closing, effect=Literal("open", (0,), False), revisable=True)),
    )


EAI_RULE_DOMAIN = _articulation_domain("eai-articulation", "open", "close", "openable")
VLABENCH_RULE_DOMAIN = _articulation_domain("vlabench-articulation", "open_door", "close_door", "closeable")
VLABENCH_RULE_DOMAIN = replace(VLABENCH_RULE_DOMAIN, actions=(*VLABENCH_RULE_DOMAIN.actions, *(
    ActionSchema(skill, ("entity",) * len(roles)) for skill, roles in SKILL_ARGUMENTS.items()
    if skill not in ("open_door", "close_door")
)))


def bind_rule_set(snapshot, domain):
    if snapshot is not None and (not isinstance(snapshot, RuleSet) or snapshot.domain.name != domain.name
                                 or not set(domain.actions) <= set(snapshot.domain.actions)
                                 or not set(domain.predicates) <= set(snapshot.domain.predicates)):
        raise ValueError(f"expected a rule set for {domain.name!r}")
    return snapshot


def observe_articulation(domain, *, episode_id, step_id, action, entity, before, after,
                         outcome, provenance, observed=True):
    """Convert native action arguments and signed simulator snapshots to evidence."""
    grounded = GroundedAction(action, (entity,))
    domain.check_action(grounded)
    return TransitionEvidence(episode_id, step_id, grounded, _signed(before, entity),
                              _signed(after, entity), outcome, provenance, observed)


def _signed(state, entity):
    is_open, is_closed = state.truth(("open", entity)), state.truth(("closed", entity))
    if is_open is True and is_closed is True:
        raise ValueError(f"conflicting articulation observations for {entity!r}")
    if is_closed is True:
        return state.update(negative=(("open", entity),))
    if is_open is True:
        return state.update(negative=(("closed", entity),))
    return state


def articulation_transition(snapshot, op, affected, before, positive, negative, capability):
    """Replace the bound capability guard and open/closed writes."""
    entity = op.subject
    if entity is None or op.action not in {"open", "close", "open_door", "close_door"}:
        return op, positive, negative, ()
    grounded = GroundedAction(op.action, (entity,))
    before = _signed(before, entity)
    managed_affordances = tuple(pair for pair in op.affordances if pair in
                                ((entity, "openable"), (entity, "closeable")))
    for subject, prop in managed_affordances:
        truth = capability(subject, prop)
        fact = (prop, subject)
        prior = before.truth(fact)
        if truth is not None and prior is not None and truth != prior:
            raise ValueError(f"conflicting capability observations for {fact!r}")
        if truth is True:
            before = before.update(positive=(fact,))
        elif truth is False:
            before = before.update(negative=(fact,))
    op = replace(op, affordances=tuple(pair for pair in op.affordances if pair not in managed_affordances))
    affected = frozenset(affected)
    managed = {(predicate, name) for predicate in ("open", "closed") for name in affected}
    yes, no = set(positive) - managed, set(negative) - managed
    effects = snapshot.resolve_effects(grounded, before)
    writes = effects.writes.truth(("open", entity))
    if writes is not None:
        established, cleared = ("open", "closed") if writes else ("closed", "open")
        yes.update((established, name) for name in affected)
        no.update((cleared, name) for name in affected)
    return op, yes, no, (False if effects.conflicts else snapshot.applicability(grounded, before),)
