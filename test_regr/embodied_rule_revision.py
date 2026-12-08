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


EAI_GRASPS = frozenset({"grab", "left_grasp", "right_grasp"})
EAI_RELEASES = frozenset({"drop", "left_release", "right_release", "right_realease", "putobjback"})
VLA_HELD_SKILLS = {"place": "at", "insert": "inside", "pour": "poured_into"}


def vlabench_observed_rule_context(env, observation, entities, descriptor):
    """Bind available native observations without filling missing facts from plans."""
    from test_regr.VLABenchAgentInterface.research.sensors import held_name

    facts = dict(descriptor.get("planning_facts", {}))
    reader = getattr(env, "read_rule_revision_facts", None)
    if callable(reader):
        facts.update(reader(observation=observation, entities=entities))
    initial = dict(facts.get("initial_state", {}))
    if "grasped_obj_name" in observation:
        name = held_name(observation["grasped_obj_name"])
        if name == "" or name in entities:
            initial["held"] = {**initial.get("held", {}), "right": name or None}
    return {**descriptor, "planning_facts": {**facts, "initial_state": initial}}


def vlabench_rule_dispatch_allowed(operation, entities, skill_arguments, context):
    from domiknows.generation.grounded import PlanningFacts
    from test_regr.VLABenchAgentInterface.semantics import PlanSemantics

    facts = PlanningFacts.parse(context["planning_facts"], entities=entities, constants=("left", "right"))
    semantics = PlanSemantics(entities, skill_arguments, facts, rule_revision=context["rule_revision"])
    _, checks = semantics.grounded_transition(semantics.initial_state(), operation["name"], operation["params"])
    return not any(check.satisfied is False for check in checks)


def joint_revision_domains():
    """The fixed-vocabulary Joint profile extends the standalone seed domains."""
    from test_regr.EmbodiedAgentInterface.utils.world_domain import ACTION_SPECS, _placement_relation_name

    unary = ("entity",)
    binary = ("entity", "entity")
    placements = {name: _placement_relation_name(name) for name in sorted(ACTION_SPECS)}
    placements = {name: relation for name, relation in placements.items() if relation is not None and name != "pour"}
    eai = replace(
        EAI_RULE_DOMAIN,
        actions=(*EAI_RULE_DOMAIN.actions, *(ActionSchema(name, unary) for name in sorted(EAI_GRASPS | EAI_RELEASES)),
                 *(ActionSchema(name, binary) for name in placements)),
        predicates=(*EAI_RULE_DOMAIN.predicates, PredicateSchema("graspable", unary, writable=False),
                    PredicateSchema("held_object", unary, writable=False),
                    *(PredicateSchema(name, binary) for name in sorted(set(placements.values())))),
        initial_rules=(*EAI_RULE_DOMAIN.initial_rules,
                       *(Rule(f"{name}:graspable", name, (Literal("graspable", (0,)),), revisable=True)
                         for name in sorted(EAI_GRASPS)),
                       *(Rule(f"{name}:placement", name, effect=Literal(relation, (0, 1)), revisable=True)
                         for name, relation in placements.items())),
    )
    vla = replace(
        VLABENCH_RULE_DOMAIN,
        actions=(*VLABENCH_RULE_DOMAIN.actions, *(ActionSchema(f"{name}:held", binary) for name in VLA_HELD_SKILLS)),
        predicates=(*VLABENCH_RULE_DOMAIN.predicates, PredicateSchema("graspable", unary, writable=False),
                    PredicateSchema("held_object", unary, writable=False),
                    *(PredicateSchema(name, binary) for name in VLA_HELD_SKILLS.values())),
        initial_rules=(*VLABENCH_RULE_DOMAIN.initial_rules,
                       Rule("pick:graspable", "pick", (Literal("graspable", (0,)),), revisable=True),
                       *(Rule(f"{name}:placement", f"{name}:held", effect=Literal(relation, (0, 1)), revisable=True)
                         for name, relation in VLA_HELD_SKILLS.items())),
    )
    return {"eai": eai, "vlabench": vla}


def action_rule_transition(snapshot, action, before, positive, negative, capability, *, held=None, managed=()):
    """Apply signed rule writes after native binding, retaining unmanaged checks."""
    if action.name not in {schema.name for schema in snapshot.domain.actions} or any(arg is None for arg in action.arguments):
        return positive, negative, ()
    props = {(name, entity): capability(entity, name) for entity in action.arguments
             for name in ("graspable", "openable", "closeable")}
    if held is not None:
        entity, value = held
        props[("held_object", entity)] = value
    yes = frozenset(fact for fact, value in props.items() if value is True)
    no = frozenset(fact for fact, value in props.items() if value is False)
    if yes & before.negative or no & before.positive:
        raise ValueError("conflicting sensed facts for a revision action")
    before = before.update(yes, no)
    result = snapshot.resolve_effects(action, before)
    guard = False if result.conflicts else snapshot.applicability(action, before)
    # Preserve an existing target on a removed effect while the native executor
    # continues to handle other locations and gripper state.
    managed = frozenset(managed)
    positive = (set(positive) - managed - result.writes.negative) | result.writes.positive
    negative = (set(negative) - managed - result.writes.positive) | result.writes.negative
    positive |= (before.positive & managed) - result.writes.negative - result.conflicts
    negative |= (before.negative & managed) - result.writes.positive - result.conflicts
    return positive, negative, (guard,)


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
