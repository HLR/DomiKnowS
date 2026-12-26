"""Observation grounding and symbolic state updates for the VLABench graph.

Evaluate an operation against the state *before* it executes, then advance
the immutable state. Partial decoders can use the same predicates once the
relevant arguments are available; missing arguments are handled by schema
validation, not interpreted as causal violations. ``primitive_observations``
exposes scene facts, equality comparisons and state membership to world_graph.
The older composite predicates are retained for public/custom-rule compatibility;
the default graph combines the primitive observations in logical constraints.
"""

from dataclasses import dataclass, replace
from domiknows.generation.grounded import GroundedState, PlanningFacts, Operation, combined
from domiknows.generation.rule_revision import GroundedAction, Outcome
from typing import Any, Mapping, Sequence
try:
    from .visibility import instruction_candidate_ids, reference_is_candidate, visible_entity_ids, reference_is_visible, reference_within_seen_range
except ImportError:
    from visibility import instruction_candidate_ids, reference_is_candidate, visible_entity_ids, reference_is_visible, reference_within_seen_range


# Every benchmark subtask pattern begins with a pick or a press; its destinations are tracked from there.
SUBTASK_STARTS = frozenset({"pick", "press"})
DESTINATION_SKILLS = frozenset({"place", "insert", "pour", "push"})

ENCLOSED_CONTAINER_KEYWORDS = (
    "cooler", "fridge", "refrigerator", "drawer", "microwave", "blender", "oven", "cabinet",
)


def is_enclosed_container(name: Any) -> bool:
    return name is not None and any(word in str(name).strip().lower() for word in ENCLOSED_CONTAINER_KEYWORDS)


def is_container_opened(container_name: Any, opened_entities) -> bool:
    """Match a receptacle or its named door/lid, never every object of its type."""
    name = str(container_name).strip().lower()
    from domiknows.embodiedAgent.obligations import some, holds
    suffixes = ("_door", " door", "_lid", " lid")
    return some(holds("alias_match", identical=value == name, component=value.endswith(suffixes),
                      belongs=value[len(name):] in suffixes and value.startswith(name))
                for value in (str(x).strip().lower() for x in opened_entities))


def is_static_fixture(name: Any) -> bool:
    lower = str(name).strip().lower()
    return any(word in lower for word in ("table", "counter", "room_", "lab_", "wall", "floor"))


def entity_mapping(entity_table: Mapping[int, str] | Sequence[str]) -> dict[int, str]:
    items = entity_table.items() if isinstance(entity_table, Mapping) else enumerate(entity_table)
    return {int(index): str(name) for index, name in items}


def resolve_pointer(value: Any, entities: Mapping[int, str]) -> tuple[str, bool]:
    """Resolve an explicit scene pointer; an empty scene has no valid pointers."""
    from domiknows.embodiedAgent.execution_lcs import eligible
    if isinstance(value, bool) or value is None:
        return str(value), False
    if isinstance(value, int) or str(value).isdigit():
        index = int(value)
        return entities.get(index, str(value)), eligible(index in entities)
    name = str(value)
    return name, eligible(name in entities.values())


def operation_schema_errors(skill, params, skill_arguments, entity_table=None, *, index=0):
    """Shared schema and grounding checks; None means the scene is unspecified."""
    if skill not in skill_arguments:
        return (f"operation {index} uses unknown skill {skill!r}",)
    errors = []
    required = set(skill_arguments[skill])
    entities = None if entity_table is None else entity_mapping(entity_table)
    for key in sorted(required):
        if key not in params:
            errors.append(f"operation {index} ({skill}) requires {key}")
        else:
            value = params[key]
            valid = type(value) is int or (isinstance(value, str) and bool(value.strip()))
            if valid and entities is not None:
                valid = resolve_pointer(value, entities)[1]
            if not valid:
                errors.append(f"operation {index} ({skill}) has invalid {key}={value!r}")
    try:
        from .world_graph import OPTIONAL_SKILL_ARGUMENTS
    except ImportError:
        from world_graph import OPTIONAL_SKILL_ARGUMENTS
    optional = set(OPTIONAL_SKILL_ARGUMENTS.get(skill, ()))
    for key in optional & params.keys():
        value = params[key]
        if not (type(value) is int or (isinstance(value, str) and bool(value.strip()))) or (entities is not None and not resolve_pointer(value, entities)[1]):
            errors.append(f"operation {index} ({skill}) has invalid {key}={value!r}")
    for key in sorted({"target_entity_name", "target_container_name"} - required - optional):
        if key in params:
            errors.append(f"operation {index} ({skill}) forbids {key}")
    for key in params.keys() - required - optional - {"target_entity_name", "target_container_name"}:
        errors.append(f"operation {index} ({skill}) has undeclared argument {key!r}")
    return tuple(errors)


@dataclass(frozen=True)
class PlanSemanticState:
    grounded: GroundedState = GroundedState()
    held_entity: str | None = None
    opened_entities: frozenset[str] = frozenset()
    destination: str | None = None
    previous_skill: str | None = None
    previous_entity: str | None = None
    completed_operations: int = 0
    completed_skills: frozenset[str] = frozenset()
    skill_history: tuple = ()
    visited_picks: frozenset[str] = frozenset()
    subtask_destinations: tuple[str, ...] = ()  # destinations since the current subtask's pick or press
    former_destinations: frozenset[str] = frozenset()  # every destination so far


@dataclass(frozen=True)
class OperationPredicates:
    valid_skill_type: bool
    valid_operation: bool
    valid_pointer: bool
    has_target_entity: bool
    has_target_container: bool
    targets_button: bool
    is_self_placement: bool
    targets_static_fixture: bool
    repeated_pick_entity: bool
    inconsistent_container: bool
    unopened_container_placement: bool


class PlanSemantics:
    """Scene-bound predicate meanings reusable by verification and decoding."""

    def __init__(self, entity_table, skill_arguments, planning_facts=None, *, visible_entities=None,
                 object_candidates=None, operation_binding=None, rule_revision=None):
        from test_regr.embodied_rule_revision import VLABENCH_RULE_DOMAIN, bind_rule_set

        self.entities = entity_mapping(entity_table)
        self.skill_arguments = skill_arguments
        self.planning = planning_facts or PlanningFacts()
        self.visible_entities = visible_entity_ids(visible_entities, self.entities)
        self.object_candidates = instruction_candidate_ids(object_candidates, self.entities)
        self.operation_binding = operation_binding
        self.rule_revision = bind_rule_set(rule_revision, VLABENCH_RULE_DOMAIN)
        self.revision_actions = frozenset(rule.action for rule in self.rule_revision.rules) if self.rule_revision else frozenset()
        if self.rule_revision is not None and operation_binding is not None:
            raise ValueError("rule revision requires the built-in VLABench operation semantics")

    def _subject(self, state, skill, entity, container):
        if self.operation_binding is not None:
            operation = self.operation_binding(skill, entity, container)
            from domiknows.embodiedAgent.history import role
            return role(operation.subject, dict(state.grounded.holdings).get(operation.hand))
        from domiknows.embodiedAgent.history import role
        return role(entity, state.held_entity)

    def initial_state(self):
        initial = self.planning.initial
        from domiknows.generation.grounded import FactState
        yes, no = set(initial.facts.positive), set(initial.facts.negative)
        from domiknows.embodiedAgent.obligations import holds
        for fact in tuple(yes):
            if len(fact) == 2:
                yes.update((fact[0], name) for name in self.entities.values()
                           if holds("propagate", linked=is_container_opened(name, (fact[1],)),
                                    relation_allowed=fact[0] in ("open", "closed"), bound=name is not None))
        from domiknows.embodiedAgent.history import signed_closure
        from domiknows.embodiedAgent.execution_lcs import hand_evidence
        hands, yes, no = hand_evidence(initial.holdings, yes, no, lambda h, x: ("held", h, x),
                                       tuple(self.entities.values()))
        initial = replace(initial, facts=FactState(*signed_closure(yes, no)), holdings=tuple(sorted(hands.items())))
        opened = frozenset(f[1] for f in initial.facts.positive if len(f) == 2 and f[0] == "open")
        prefix = self.planning.completed_skill_prefix
        return PlanSemanticState(grounded=initial, held_entity=dict(initial.holdings).get("right"),
                                 opened_entities=opened, completed_operations=len(prefix), completed_skills=frozenset(prefix), skill_history=tuple(prefix))

    def grounded_transition(self, state, skill, params):
        snapshot = self.rule_revision
        definition = snapshot.extensions.skill(skill) if snapshot is not None and snapshot.extensions is not None else None
        if definition is not None:
            return self._revision_transition(state, definition, params)
        entity, container = self._arguments(params)
        if self.operation_binding is not None:
            operation = self.operation_binding(skill, entity, container)
            return self.planning.evaluate(state.grounded, operation,
                                          holding_fact=lambda hand, obj: ("held", hand, obj))
        subject = self._subject(state, skill, entity, container)
        places = skill in ("place", "insert", "pour")
        from domiknows.embodiedAgent.execution_lcs import requirements
        from domiknows.embodiedAgent.obligations import holds
        needs_open = holds("needs_open", inside_required=False, placement=places,
                           enclosed=is_enclosed_container(container))
        op = Operation(skill, subject, container, "right", grasp=skill == "pick",
                       release=skill in ("place", "insert"),
                       writes=tuple(x for x in (subject, container) if x is not None),
                       preconditions=(("open", container),) if needs_open else (),
                       **requirements(subject, grasp=skill == "pick", opening=skill in ("open_door", "open_laptop"),
                                      closing=skill == "close_door", pour=skill == "pour", placement=places,
                                      carry=skill == "lift", push=skill == "push", targeted=container is not None,
                                      inside=skill == "insert", visual=True))
        if __package__:
            from .knowledge.transition_lcs import visual_effects
        else:
            from knowledge.transition_lcs import visual_effects
        doors = tuple(name for name in self.entities.values() if is_container_opened(name, (entity,))) \
            if entity is not None and skill in ("open_door", "close_door") else ()
        yes, no, clear = visual_effects(skill, entity, subject, container,
                                        container is not None and is_enclosed_container(container), doors)
        revision = ()
        preserve_location = frozenset()
        if self.rule_revision is not None and skill in ("open_door", "close_door"):
            from test_regr.embodied_rule_revision import articulation_transition

            affected = tuple(name for name in self.entities.values() if is_container_opened(name, (entity,)))
            op, yes, no, revision = articulation_transition(
                self.rule_revision, op, affected, state.grounded.facts, yes, no, self.planning.capability,
            )
            yes, no = list(yes), list(no)
        for monitor in self.planning.monitors:
            effects = getattr(monitor, "effects", None)
            if callable(effects):
                yes.extend(effects(skill, entity))
            for fact in getattr(monitor, "tracked_locations", ()):
                if holds("invalidate_location", owner=fact[1] == subject, grasp=skill == "pick",
                         places=places, changed=fact[2] != container):
                    no.append(fact)
        if skill in self.revision_actions and skill not in ("open_door", "close_door"):
            try:
                action = self.revision_action(skill, params)
            except ValueError:
                return state.grounded, (combined("affordance", [False]),)
            resolver = self.rule_revision
            effects = resolver.resolve_effects(action, state.grounded.facts)
            revision = (False if effects.conflicts else resolver.applicability(action, state.grounded.facts),)
            positive, negative = set(effects.writes.positive), set(effects.writes.negative)
            positive.update(("closed", *fact[1:]) for fact in effects.writes.negative if fact[0] == "open")
            negative.update(("closed", *fact[1:]) for fact in effects.writes.positive if fact[0] == "open")
            from domiknows.embodiedAgent.obligations import resolve
            yes, no = resolve(set(yes), set(no), positive, negative)
        if self.rule_revision is not None:
            from test_regr.embodied_rule_revision import VLA_HELD_SKILLS, action_rule_transition

            definitions = {schema.name for schema in self.rule_revision.domain.actions}
            if skill == "pick" and entity and "place:held" in definitions:
                op = replace(op, affordances=tuple(pair for pair in op.affordances if pair[1] != "graspable"))
                yes, no, revision = action_rule_transition(
                    self.rule_revision, GroundedAction(skill, (entity,)), state.grounded.facts,
                    yes, no, self.planning.capability,
                )
            managed_action = f"{skill}:held"
            if managed_action in definitions and skill in VLA_HELD_SKILLS and subject and container:
                preserve_location = frozenset({(VLA_HELD_SKILLS[skill], subject, container)})
                actually_held = dict(state.grounded.holdings)
                holding = actually_held.get("right") == subject if "right" in actually_held else None
                yes, no, contextual = action_rule_transition(
                    self.rule_revision, GroundedAction(managed_action, (subject, container)), state.grounded.facts,
                    yes, no, self.planning.capability, held=(subject, holding), managed=preserve_location,
                )
                checks = (*revision, *contextual)
                revision = (False if False in checks else None if None in checks else True,)
        return self.planning.evaluate(state.grounded, op, positive=yes, negative=no, clear_relations=clear,
                                      revised_precondition=revision, preserve_clear_facts=preserve_location,
                                      holding_fact=lambda hand, obj: ("held", hand, obj))

    def revision_action(self, skill, params):
        errors = operation_schema_errors(skill, params, self.skill_arguments, self.entities)
        if errors:
            raise ValueError("; ".join(errors))
        return GroundedAction(skill, tuple(resolve_pointer(params[role], self.entities)[0]
                                           for role in self.skill_arguments[skill]))

    def dispatch_revision_skill(self, skill, params, state, native_executor, *, on_step=None):
        """Execute a new skill with this episode's pinned skill table."""
        if self.rule_revision is None:
            raise ValueError("skill dispatch requires a pinned rule revision")
        action = self.revision_action(skill, params)
        _, checks = self.grounded_transition(state, skill, params)
        facts = state.grounded.facts
        from domiknows.embodiedAgent.execution_lcs import execution_step
        if not execution_step(True, checks):
            return Outcome.PRECONDITION_REJECTED, facts
        return self.rule_revision.dispatch(action, facts, native_executor, on_step=on_step)

    def _revision_transition(self, state, definition, params):
        snapshot = self.rule_revision
        try:
            action = self.revision_action(definition.schema.name, params)
        except ValueError:
            return state.grounded, (combined("affordance", [False]),)
        effects = snapshot.resolve_effects(action, state.grounded.facts)
        guard = False if effects.conflicts else snapshot.applicability(action, state.grounded.facts)
        writes = effects.writes
        if not definition.steps:
            entity, container = self._arguments(params)
            operation = Operation(action.name, entity, container, writes=action.arguments)
            return self.planning.evaluate(state.grounded, operation, positive=writes.positive,
                                          negative=writes.negative, revised_precondition=(guard,))
        checks = [combined("affordance", [guard], labels=("composed skill preconditions hold",))]
        for template in definition.steps:
            step = template.ground(action.arguments)
            bound = dict(zip(self.skill_arguments[step.name], step.arguments))
            predicates = self.evaluate_operation(state, step.name, bound)
            from domiknows.embodiedAgent.obligations import holds, enabled, every
            valid = holds("expanded_step", schema=predicates.valid_operation, pointer=predicates.valid_pointer,
                          check_distinct=enabled("distinct"), self_transfer=predicates.is_self_placement,
                          fixture=predicates.targets_static_fixture, repeated=predicates.repeated_pick_entity,
                          wrong_target=predicates.inconsistent_container,
                          inaccessible=predicates.unopened_container_placement)
            successor, step_checks = self.grounded_transition(state, step.name, bound)
            checks.append(combined("affordance", [valid], labels=(f"expanded skill {step.name} is valid",)))
            checks.extend(step_checks)
            state = self.advance(state, step.name, bound, grounded=successor)
        values = [holds("expansion_agrees", declared=True, known=state.grounded.facts.truth(fact) is not None,
                        same=state.grounded.facts.truth(fact) == writes.truth(fact))
                  for fact in writes.positive | writes.negative]
        if values:
            checks.append(combined("affordance", [every(values)], labels=("composed skill effects match expansion",)))
        return state.grounded, tuple(checks)

    def _arguments(self, params):
        entity = params.get("target_entity_name")
        container = params.get("target_container_name")
        return (
            resolve_pointer(entity, self.entities)[0] if entity is not None else None,
            resolve_pointer(container, self.entities)[0] if container is not None else None,
        )

    def evaluate_operation(self, state: PlanSemanticState, skill: str, params: Mapping[str, Any]) -> OperationPredicates:
        entity, container = self._arguments(params)
        from domiknows.embodiedAgent.obligations import holds
        placement = skill in ("place", "pour", "insert")
        subject = self._subject(state, skill, entity, container)
        return OperationPredicates(
            valid_skill_type=skill in self.skill_arguments,
            valid_operation=not operation_schema_errors(skill, params, self.skill_arguments, self.entities),
            valid_pointer=all(resolve_pointer(params[key], self.entities)[1]
                              for key in ("target_entity_name", "target_container_name") if key in params),
            has_target_entity="target_entity_name" in params,
            has_target_container="target_container_name" in params,
            targets_button=any(value is not None and "button" in value.lower() for value in (entity, container)),
            is_self_placement=holds("self_transfer", destination=container is not None, same=subject == container,
                                    placement=placement, push=skill == "push", named=entity is not None),
            targets_static_fixture=holds("fixture_pick", pick=skill == "pick", named=entity is not None,
                                         static=is_static_fixture(entity)),
            repeated_pick_entity=holds("repeat_pick", pick=skill == "pick", named=entity is not None,
                                       visited=entity in state.visited_picks, reusable=entity in self.planning.reusable_entities),
            inconsistent_container=holds("wrong_destination", destination=container is not None,
                                         expected=(expected := self.planning.destination_for(skill, subject)) is not None,
                                         matches=container == expected),
            unopened_container_placement=holds("blocked_container", placement=placement, destination=container is not None,
                                               enclosed=is_enclosed_container(container),
                                               opened=is_container_opened(container, state.opened_entities),
                                               supplied=self.planning.supplied,
                                               denied=state.grounded.facts.truth(("open", container)) is False,
                                               closed=state.grounded.facts.truth(("closed", container)) is True),
        )

    def primitive_observations(self, state, skill, params):
        """Ground atomic comparisons; policy combinations live in world_graph.

        Membership/identity and measured attributes are observations. For
        example, picking a static fixture is forbidden by an LC combining
        ``pick`` with ``entity_is_static_fixture``, not by this adapter.
        """
        entity, container = self._arguments(params)
        subject = self._subject(state, skill, entity, container)
        expected = self.planning.destination_for(skill, subject)
        try:
            from .world_domain import OPTIONAL_SKILL_ARGUMENTS
        except ImportError:
            from world_domain import OPTIONAL_SKILL_ARGUMENTS
        allowed = set(self.skill_arguments.get(skill, ())) | set(OPTIONAL_SKILL_ARGUMENTS.get(skill, ()))

        from domiknows.embodiedAgent.obligations import enabled
        from domiknows.embodiedAgent.binding_lcs import ready, visual_needs_hand

        def usable(key):
            value = params.get(key)
            return value is not None and value != "" and not isinstance(value, bool) and resolve_pointer(value, self.entities)[1]

        entity_known, entity_candidate = reference_is_candidate(
            params.get("target_entity_name"), skill, "target_entity_name", self.entities, self.object_candidates)
        container_known, container_candidate = reference_is_candidate(
            params.get("target_container_name"), skill, "target_container_name", self.entities, self.object_candidates)
        return {
            "has_undeclared_argument": bool(params.keys() - allowed),
            "entity_candidates_known": entity_known,
            "entity_is_instruction_candidate": entity_candidate,
            "container_candidates_known": container_known,
            "container_is_instruction_candidate": container_candidate,
            "visibility_supplied": self.visible_entities is not None,
            "entity_seen_initially": reference_is_visible(params.get("target_entity_name"), self.entities, self.visible_entities),
            "container_seen_initially": reference_is_visible(params.get("target_container_name"), self.entities, self.visible_entities),
            "entity_within_seen_range": reference_within_seen_range(params.get("target_entity_name"), self.entities, self.visible_entities),
            "container_within_seen_range": reference_within_seen_range(params.get("target_container_name"), self.entities, self.visible_entities),
            "entity_value_usable": usable("target_entity_name"),
            "container_value_usable": usable("target_container_name"),
            "entity_resolves": resolve_pointer(params.get("target_entity_name"), self.entities)[1],
            "container_resolves": resolve_pointer(params.get("target_container_name"), self.entities)[1],
            "entity_is_button": entity is not None and "button" in entity.lower(),
            "container_is_button": container is not None and "button" in container.lower(),
            "distinct_enabled": enabled("distinct"),
            "subject_ready": ready(subject, state.held_entity, visual_needs_hand(skill, container is not None)),
            "subject_equals_destination": container is not None and subject == container,
            "entity_is_static_fixture": entity is not None and is_static_fixture(entity),
            "next_is_pick": skill == "pick",
            "next_is_placement": skill in ("place", "pour", "insert"),
            "next_has_entity": entity is not None,
            "next_has_destination": container is not None,
            "target_previously_picked": entity in state.visited_picks,
            "target_reusable": entity in self.planning.reusable_entities,
            "expected_destination_known": expected is not None,
            "destination_matches_expected": container == expected,
            "destination_is_enclosed": is_enclosed_container(container),
            "destination_was_opened": is_container_opened(container, state.opened_entities),
            "planning_facts_supplied": self.planning.supplied,
            "open_observed_false": state.grounded.facts.truth(("open", container)) is False,
            "closed_observed_true": state.grounded.facts.truth(("closed", container)) is True,
            "destination_used_in_subtask": container is not None and container in state.subtask_destinations,
            "target_was_destination": entity is not None and entity in state.former_destinations,
        }

    def advance(self, state: PlanSemanticState, skill: str, params: Mapping[str, Any], *, grounded=None, checks=()) -> PlanSemanticState:
        from domiknows.embodiedAgent.interval_lcs import Event, committed, project_role
        from domiknows.embodiedAgent.obligations import holds
        if grounded is None:
            grounded, checks = self.grounded_transition(state, skill, params)
        if not committed(checks):
            return state
        entity, container = self._arguments(params)
        from domiknows.embodiedAgent.history import history_set
        event = Event(state.completed_operations, skill, "agent", "right",
                      self._subject(state, skill, entity, container), container)
        observed = event.visible(True)
        if not observed:
            return replace(state, grounded=grounded, held_entity=dict(grounded.holdings).get("right"))
        history = state.skill_history + (skill,)
        completed = history_set(state.completed_skills, project_role(observed, True, skill))
        if self.operation_binding is not None:
            return replace(state, grounded=grounded, completed_operations=len(history), skill_history=history,
                           completed_skills=completed)
        held = dict(grounded.holdings).get("right")
        opened = frozenset(f[1] for f in grounded.facts.positive if len(f) == 2 and f[0] == "open")
        picks = project_role(observed, skill == "pick", entity)
        targets = project_role(observed, skill in DESTINATION_SKILLS, container)
        reset = holds("reset_history", visible=observed, boundary=skill in SUBTASK_STARTS)
        recent = history_set(set(state.subtask_destinations), targets, reset=reset)
        return replace(state, grounded=grounded, held_entity=held, opened_entities=frozenset(opened),
                       destination=state.destination if state.destination is not None else container,
                       previous_skill=skill, previous_entity=entity,
                       completed_operations=len(history), skill_history=history,
                       completed_skills=completed,
                       visited_picks=history_set(state.visited_picks, picks),
                       subtask_destinations=tuple(sorted(recent)),
                       former_destinations=history_set(state.former_destinations, targets))

    @staticmethod
    def premature_composite_eos(state: PlanSemanticState, *, min_operations=None, required_skills=None) -> bool:
        from domiknows.embodiedAgent.binding_lcs import history_complete
        return not history_complete(state.completed_operations, min_operations, required_skills, state.skill_history or state.completed_skills)
