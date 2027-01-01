"""EAI action adapter for the shared predicate compiler and grounded state.

Only public scene observations and explicit planning facts initialize decoding. The
reference-derived PreparedEAIGoal state is deliberately not an input.
"""

from dataclasses import dataclass, replace

from domiknows.generation.grounded_facts import GroundedState

from domiknows.generation.grounded import PlanningFacts, Operation, observations, report, FactState
from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding,
    PredicateConstrainedDFA,
    PredicateEvent,
    SemanticTransition,
    compile_predicate_constraints,
    find_predicate_monitor,
    PredicateMonitorDFA,
)
from .world_domain import ACTION_SPECS
from .world_runtime import _precondition_status


def world_predicate_bindings(world):
    from domiknows.generation.grounded import predicate_bindings

    bindings = [
        PredicateBinding(world.action, "operation", "operation"),
        PredicateBinding(world.trajectory, "episode", "episode"),
    ]
    bindings += [
        PredicateBinding(c, "action:" + name, "operation") for name, c in world.actions.items()
    ]
    bindings += [
        PredicateBinding(c, "precondition:" + name, "operation")
        for name, c in world.precondition_concepts.items()
    ]
    bindings += [
        PredicateBinding(c, "fact:" + name, "operation") for name, c in world.facts.items()
    ]
    bindings += predicate_bindings(world.grounded_constraints)
    return bindings


def compile_world_constraints(world, *, defaults_only=False):
    graph = world.graph
    if defaults_only:
        from types import SimpleNamespace

        graph = SimpleNamespace(
            logicalConstrains={
                key: lc
                for key, lc in graph.logicalConstrains.items()
                if any(lc is default for default in world.default_constraints)
            }
        )
    return compile_predicate_constraints(graph, world_predicate_bindings(world))


@dataclass(frozen=True)
class CompiledEAIPlannerDFA(PredicateConstrainedDFA):
    world_constraint_bundle: object = None
    generation_graph: object = None
    requires_nonempty_plan: bool = False


def compile_eai_policy(graph, generation, world):
    """Compile the shared grammar and world program once, then bind per task."""
    from domiknows.generation import constraints_to_dfa_from_graph

    from domiknows.graph.logicalConstrain import atLeastAL

    grammar = constraints_to_dfa_from_graph(
        graph, generation, on_unsupported="raise", minimize=False
    )
    return CompiledEAIPlannerDFA.from_dfa(
        grammar, compile_world_constraints(world),
        world_constraint_bundle=world, generation_graph=graph,
        # The initial EOS exception may bypass the action-start rule only.
        requires_nonempty_plan=any(
            isinstance(lc, atLeastAL) and lc.headLC and lc.active
            for lc in graph.logicalConstrains.values()
        ),
    )


_UNSET = object()
_FINISHED_LIMIT = 1 << 16


def observed_entity_allowed(entity, entities, indexed_categories):
    """Allow explicit identities and indexed labels of class-only observations."""
    from test_regr.EmbodiedAgentInterface.reward import _entity_parts

    category, instance = _entity_parts(entity)
    from domiknows.embodiedAgent.execution_lcs import eligible
    return eligible(entity in entities, instance is not None, category in indexed_categories)


@dataclass(frozen=True)
class EAIState:
    grounded: object
    pending: str | None = None
    args: tuple = ()
    ended: bool = False
    # Only goals that inspect earlier snapshots need a trace in the DFA key.
    history: tuple = ()
    command_index: int = 0
    extra_entities: frozenset = frozenset()
    placed: tuple = ()


def valid_placement_arguments(action, args, holdings):
    # The serialized NEXTTO_ONTOP token denotes two distinct roles.
    if not action.endswith("_nextto_ontop"):
        return True
    hand = "left" if action.startswith("left_") else "right"
    from domiknows.embodiedAgent.obligations import every, holds
    return len(args) == 2 and every(holds("distinct", transfer=True, same=dict(holdings).get(hand) == arg)
                                    for arg in args)


def observed_arguments(action, entity, entities, categories, facts):
    """Resolve a serialized argument against the scene at this step."""
    if action.endswith("_nextto_ontop"):
        pairs = [(first, entity[len(first)+1:]) for first in entities
                 if entity.startswith(first + "_") and entity[len(first)+1:] in entities]
        if len(pairs) == 1:
            return pairs[0]
    parent, sep, index = entity.rpartition("_part_")
    if sep and index in {"0", "1"} and parent in entities:
        from domiknows.embodiedAgent.obligations import holds
        return (entity,) if holds("part_exists", parent_known=parent in entities,
                                  decomposed=("sliced", parent) in facts, part_known=index in {"0", "1"}) else None
    if observed_entity_allowed(entity, entities, categories):
        return (entity,)
    return None


@dataclass(frozen=True)
class EAITransitionState(GroundedState):
    placements: frozenset = frozenset()


class EAIExecutor:
    def __init__(self, world, context, entities):
        from test_regr.embodied_rule_revision import EAI_RULE_DOMAIN, bind_rule_set

        self.world = world
        self.context = dict(context or {})
        self.rule_revision = bind_rule_set(self.context.get("rule_revision"), EAI_RULE_DOMAIN)
        self.context["generation_entity_types"] = tuple(
            self.context.get("generation_entity_types") or ()
        )
        self.planning = PlanningFacts.parse(
            self.context.get("planning_facts"),
            entities=entities,
            default_destination=self.context.get("task_target_container"),
            constants=("left", "right", "character"),
        )
        initial = self.planning.initial
        def signed(facts):
            yes, no = set(), set(facts.negative)
            for f in facts.positive:
                if f[0].startswith("not_"):
                    no.add((f[0][4:], *f[1:]))
                else:
                    yes.add(f)
            from domiknows.embodiedAgent.history import signed_closure
            return FactState(*signed_closure(yes, no))

        self.signed = signed
        observed = signed(initial.facts)
        from domiknows.embodiedAgent.execution_lcs import hand_evidence
        holdings, yes, no = hand_evidence(initial.holdings, observed.positive, observed.negative,
                                         lambda h, x: ("holds_lh" if h == "left" else "holds_rh", "character", x))
        observed = FactState(frozenset(yes), frozenset(no))
        self.planning = replace(
            self.planning,
            initial=replace(initial, facts=observed, holdings=tuple(sorted(holdings.items()))),
            goals=signed(self.planning.goals),
            preserve=signed(self.planning.preserve),
        )

        from domiknows.embodiedAgent.shared_lcs import SharedMonitor
        # Signed holds_lh / holds_rh facts and explicit hand maps bind the same resumption evidence.
        if self.planning.monitors:
            self.planning = replace(self.planning, monitors=tuple(
                replace(m, initial=self.planning.initial.holdings) if isinstance(m, SharedMonitor) else m
                for m in self.planning.monitors))
        plan = self.planning
        if plan.required_skill_sequence or plan.skill_cycle:
            paths = (plan.required_skill_sequence,) if plan.required_skill_sequence else ()
            sequence = SharedMonitor(paths, plan.skill_cycle, plan.completed_skill_prefix)
            self.planning = replace(plan, monitors=(*plan.monitors, sequence))

    def advance(self, state, name, args, *, include_operation=False):
        from test_regr.EmbodiedAgentInterface.reward import (
            _ActionEvent,
            apply_observed_action,
            _placement_relation,
            _side_for_action,
        )

        hand = _side_for_action(name)
        entity = args[0] if args else None
        holdings = dict(state.holdings)
        grasp = any(word in name for word in ("grasp", "grab", "pickup", "take"))
        explicit = getattr(args, "source", None)
        from domiknows.embodiedAgent.sources import matches_source
        from domiknows.embodiedAgent.obligations import holds, some
        if explicit and not some(matches_source(obj, explicit) for obj in holdings.values()):
            raise ValueError("Command source is not held")
        from domiknows.embodiedAgent.history import choose_hand
        selected = explicit
        if name == "pour":
            from .effect_runtime import pour_source
            selected = explicit or pour_source(state.facts.positive, entity)
        hand = hand or choose_hand(holdings, selected or entity, grasp)
        transfer = "transfer_contents" in name
        relation = _placement_relation(name)
        if name.endswith("_nextto_ontop") and len(args) == 2:
            entity = args[1]
        destination = entity if relation or name == "pour" else None
        if relation:
            from .effect_runtime import placement_source
            selected = explicit or placement_source(name, holdings, entity, _side_for_action(name))
            if selected:
                hand = _side_for_action(name) or choose_hand(holdings, selected)
                from ..reward import _entities_match
                if name == "puton" and entity and _entities_match(selected, entity):
                    destination = "character"
        subject = selected if destination is not None else entity
        occupied = (holdings.get(hand),) if _side_for_action(name) else tuple(holdings.values())
        available = holds("source_available", selected=subject is not None,
                          occupied=some(x is not None for x in occupied))
        distinct = holds("distinct", transfer=destination is not None, same=subject == destination)
        valid_binding = holds("all", a=distinct, b=available if destination is not None else True)
        from .observed_effects import observed_effects, placement_receipts, releases_hand
        release = releases_hand(name, relation, subject, holdings.get(hand))
        from .world_facts import precondition_observations
        source = set(state.facts.positive)
        for h, obj in state.holdings:
            if obj is not None:
                source.add(("holds_lh" if h == "left" else "holds_rh", "character", obj))
        receipts = getattr(state, "placements", frozenset())
        from domiknows.embodiedAgent.interval_lcs import Event
        witnessed = next((obj for (side, action, roles), obj in receipts
                          if Event(0, action, "agent", side, obj, roles).matches(
                              Event(0, name, "agent", hand, obj, tuple(args)))), None)
        primitive = precondition_observations(
            name, args, source, self.context["generation_entity_types"],
            source_known=hand in holdings, selected_hand=hand,
            selected_source=(subject or witnessed) if destination is not None else None,
            selection_available=valid_binding,
            negative=state.facts.negative)
        from domiknows.embodiedAgent.transitions import decide
        already = decide("idempotent", placement=primitive["matching_placement_exists"],
                         release_tuple=primitive["matching_release_relation_exists"])
        from domiknows.embodiedAgent.execution_lcs import requirements
        needs_open = holds("needs_open", inside_required=relation == "inside", placement=bool(relation),
                           enclosed=False)
        observational = name in {"find", "lookat", "watch", "turnto", "read", "pointat"}
        op = Operation(
            name,
            subject,
            destination,
            hand,
            grasp=grasp,
            release=release,
            **requirements(subject, grasp=grasp, opening=name in ("open", "close"), pour=name == "pour",
                           placement=bool(relation), carry=name == "pour", inside=relation == "inside",
                           release_action=name in {"drop", "putobjback", "left_release", "right_release", "right_realease"}),
            writes=() if observational else tuple(x for x in (subject, destination) if x),
            relation=relation,
            idempotent=already,
            preconditions=(("open", destination),) if needs_open else (),
        )
        base = source if transfer else apply_observed_action(_ActionEvent(name, args), source, world_bundle=self.world)
        predicted = observed_effects(name, args, subject, destination, relation, source, base,
                                     grasp=grasp, behavior=self.context.get("behavior_graph_observed"))
        predicted_signed = self.signed(FactState(frozenset(predicted)))
        positive = predicted_signed.positive - source
        negative = (source - predicted_signed.positive) | predicted_signed.negative
        from domiknows.embodiedAgent.shared_lcs import requires_contact
        from domiknows.embodiedAgent.guidance import physically_possible
        contact = requires_contact(name)
        revision = ()
        preserve_location = frozenset()
        if self.rule_revision is not None:
            from domiknows.generation.rule_revision import GroundedAction
            from test_regr.embodied_rule_revision import (
                EAI_GRASPS, EAI_RELEASES, action_rule_transition, articulation_transition,
            )

            op, positive, negative, revision = articulation_transition(
                self.rule_revision, op, (entity,), state.facts, positive, negative, self.planning.capability,
            )
            actions = {schema.name for schema in self.rule_revision.domain.actions}
            if subject is not None and relation and destination is not None and name in actions:
                preserve_location = frozenset({(relation, subject, destination)})
                positive, negative, revision = action_rule_transition(
                    self.rule_revision, GroundedAction(name, (subject, destination)), state.facts,
                    positive, negative, self.planning.capability, held=(subject, True), managed=preserve_location,
                )
            elif subject is not None and name in actions and name in EAI_GRASPS | EAI_RELEASES:
                if name in EAI_GRASPS:
                    op = replace(op, affordances=tuple(pair for pair in op.affordances if pair[1] != "graspable"))
                known = holdings.get(hand) == subject if hand in holdings else None
                positive, negative, revision = action_rule_transition(
                    self.rule_revision, GroundedAction(name, (subject,)), state.facts, positive, negative,
                    self.planning.capability, held=(subject, known),
                )
        next_state, checks = self.planning.evaluate(
            state,
            op,
            positive=positive,
            negative=negative,
            revised_precondition=(*revision, physically_possible(entity, hand, state, contact=contact))
            if contact else revision,
            attempted_effects=True,
            holding_fact=lambda hand, obj: (
                "holds_lh" if hand == "left" else "holds_rh",
                "character",
                obj,
            ),
            clear_relations=tuple(
                (r, subject)
                for r in ("inside", "ontop", "under", "onfloor")
                if holds("invalidate_location", owner=subject is not None, grasp=grasp,
                         places=bool(relation), changed=not transfer)
            ),
            preserve_clear_facts=preserve_location,
        )
        if not valid_binding:
            next_state = state
        receipts = placement_receipts(receipts, state, next_state, op, args)
        if receipts and valid_binding:
            next_state = EAITransitionState(**vars(next_state), placements=receipts)
        values = {"operation": True, **observations(checks)}
        values.update({"action:" + action: name == action for action in self.world.actions})
        values.update({"fact:" + key: truth for key, truth in primitive.items()})
        for kind in self.world.precondition_concepts:
            _applicable, satisfied = _precondition_status(
                kind, name, args, source, primitive=primitive
            )
            values["precondition:" + kind] = bool(satisfied)
        if include_operation:
            return next_state, checks, values, op
        return next_state, checks, values

    def audit_details(self, events):
        state = self.planning.initial
        values, checks, operation_checks = [], [], []
        for event in events:
            state, result, facts = self.advance(state, event.name, event.args)
            values.append(facts)
            operation_checks.append(result)
            checks.extend(result)
        final = self.planning.completion(state)
        checks.append(final)
        return (
            values,
            {"episode": True, **observations((final,))},
            report(checks),
            operation_checks,
            final,
        )

    def audit(self, events):
        return self.audit_details(events)[:3]


def _goal_context(world, context):
    """Ground public SimpleTL and PDDL without consulting a demonstrated plan."""
    from ..observed_reward import prepare_observed_eai_goal
    from ..reward import _parse_tl_goal

    goal = context.get("observed_goal")
    text = context.get("tl_goal")
    if not text:
        return context, goal
    model = context.get("transition_model") or ""
    if model.strip():
        goal = prepare_observed_eai_goal(context, world_bundle=world)
        scene = goal.policy_context(planning_facts=context.get("planning_facts"))
        return {**context, **scene}, goal
    if goal is not None:
        goal = replace(goal, ast=_parse_tl_goal(text))
    return context, goal


class EAIAdapter:
    def __init__(self, world, vocabulary, context):
        from ..observed_reward import explicit_goal, needs_goal_history

        self.vocabulary = vocabulary
        self.world = world
        # Snapshot the declaration when binding. The release shortcut must
        # respect explicit deactivation without changing already-bound DFAs.
        self.check_release = all(
            rule.active for rule in world.graph.logicalConstrains.values()
            if rule.name == "grounded__holding"
        )
        context, self.goal = _goal_context(world, context)
        entities = context.get("entities") or context.get("entity_table")
        if isinstance(entities, dict):
            entities = entities.values()
        # Vocabulary identities are a syntactic universe, never a source of state/goal truth.
        if not entities:
            entities = set(context.get("generation_entity_types") or ())
            entities.update(
                x for x in vocabulary.tokens if x not in world.actions and x != vocabulary.eos_token
            )
        self.commands = context.get("vh_sources")
        self.executor = EAIExecutor(world, context, entities)
        self.aliases = context.get("observation_entity_aliases") or {}
        self.observed_entities = frozenset(entities) if context.get("require_observed_entities") else None
        self.indexed_categories = frozenset(context.get("observation_indexed_categories") or ())
        if self.goal is None and context.get("tl_goal"):
            self.goal = explicit_goal(context["tl_goal"], entities, self.aliases, self.indexed_categories)
        self.trace_goal = self.goal is not None and needs_goal_history(self.goal, world)
        self.start_state = EAIState(self.executor.planning.initial)
        self._finished = {}

    def goal_satisfied(self, state):
        if self.goal is None:
            return True
        from ..observed_reward import goal_with_entities, observed_goal_outcomes

        events = tuple(event for _, event in state.history)
        states = [facts for facts, _ in state.history] + [state.grounded.facts]
        goal = goal_with_entities(self.goal, state.extra_entities)
        from domiknows.embodiedAgent.obligations import every
        return goal is not None and every(observed_goal_outcomes(goal, states, events, self.world))

    def finish(self, state):
        if state.pending is None:
            return SemanticTransition(state)
        # Closing the pending action depends on the state alone, yet every candidate next token of that state
        # closes it again (an action, the end token, ...): compute it once per state.
        cached = self._finished.get(state, _UNSET)
        if cached is _UNSET:
            cached = self._finish(state)
            if len(self._finished) >= _FINISHED_LIMIT:
                self._finished.clear()
            self._finished[state] = cached
        return cached

    def _finish(self, state):
        if not valid_placement_arguments(state.pending, state.args, state.grounded.holdings):
            return None
        if len(state.args) < ACTION_SPECS[state.pending].min_args:
            return None
        from domiknows.generation.grounded import requirement_events

        from domiknows.embodiedAgent.unity.commands import bind
        args = bind(self.commands, state.command_index, state.pending, state.args, state.grounded.holdings)
        if args is None:
            return None
        from domiknows.embodiedAgent.guidance import physically_possible, supports_posture
        if (args and self.goal is not None and self.goal.domain == "virtualhome"
                and not supports_posture(state.pending, args[0], state.grounded.facts.positive)):
            return None
        from domiknows.embodiedAgent.shared_lcs import requires_contact
        from ..reward import _side_for_action
        if args and not physically_possible(
                args[0], _side_for_action(state.pending), state.grounded, placed=state.placed,
                release=self.check_release and state.pending.endswith(("_release", "_realease")),
                contact=requires_contact(state.pending)):
            return None
        from domiknows.embodiedAgent.transitions import ConflictingEffects
        try:
            successor, checks, values, operation = self.executor.advance(
                state.grounded, state.pending, args, include_operation=True)
        except ConflictingEffects:
            return None
        placed = tuple(sorted((key[0], obj) for key, obj in getattr(successor, "placements", ())))
        history = state.history
        if self.trace_goal:
            from domiknows.embodiedAgent.history import Witness
            history += ((state.grounded.facts, Witness.from_operation(operation, state.args)),)
        extra = state.extra_entities
        if self.goal is not None and (self.goal.indexed_categories or self.goal.landmarks):
            extra = extra.union(name for name in state.args if name not in self.goal.types)
        return SemanticTransition(
            EAIState(successor, command_index=state.command_index+1 if self.commands else 0, history=history, extra_entities=extra, placed=placed),
            (
                PredicateEvent("operation", values),
                *requirement_events(self.world.grounded_constraints, checks),
            ),
        )

    def step(self, state, symbol):
        from test_regr.EmbodiedAgentInterface.reward import _normalize_name

        if self.goal is not None and self.goal.unresolved:
            return None
        token = self.vocabulary.token_for_label(int(symbol))
        if state.ended:
            return SemanticTransition(state) if token == self.vocabulary.eos_token else None
        if token == self.vocabulary.eos_token:
            result = self.finish(state)
            if result is None or not self.goal_satisfied(result.state):
                return None
            ended = replace(result.state, ended=True)
            return SemanticTransition(ended, result.events + self.acceptance_events(ended))
        token = _normalize_name(token)
        if token in self.world.actions:
            previous = self.finish(state)
            if previous is None:
                return None
            successor = replace(previous.state, pending=token)
            if ACTION_SPECS[token].max_args == 0:
                result = self.finish(successor)
                if result is None:
                    return None
                return SemanticTransition(result.state, previous.events + result.events)
            return SemanticTransition(successor, previous.events)
        if state.pending is None:
            return None
        entity = self.aliases.get(token, token)
        args = (entity,)
        if self.observed_entities is not None:
            args = observed_arguments(state.pending, entity, self.observed_entities,
                                      self.indexed_categories, state.grounded.facts.positive)
            if args is None:
                return None
        successor = replace(state, args=state.args + args)
        if len(successor.args) > ACTION_SPECS[state.pending].max_args:
            return None
        if len(successor.args) == ACTION_SPECS[state.pending].max_args:
            return self.finish(successor)
        return SemanticTransition(successor)

    def is_accepting(self, state):
        return state.ended and state.pending is None

    def acceptance_events(self, state):
        from domiknows.generation.grounded import requirement_events

        completion = self.executor.planning.completion(state.grounded)
        return (
            PredicateEvent(
                "episode", {"episode": True, **observations((completion,))}, "completion"
            ),
            *requirement_events(self.world.grounded_constraints, (completion,)),
        )


def _goal_literals(goal):
    from ..reward import _And, _Atom, _Not, _Quantifier, _normalize_name
    from ..observed_reward import _quantifier_domain

    def visit(node, bindings):
        if isinstance(node, _And):
            for part in node.args:
                yield from visit(part, bindings)
        elif isinstance(node, _Quantifier) and node.kind == "forall":
            domain, body = _quantifier_domain(node, goal)
            for name in sorted(domain):
                yield from visit(body, {**bindings, node.variable: name})
        else:
            atom = node.arg if isinstance(node, _Not) else node
            if isinstance(atom, _Atom) and atom.args:
                args = tuple(_normalize_name(bindings.get(arg, arg)) for arg in atom.args)
                yield atom is node, _normalize_name(atom.name), args

    return tuple(visit(goal.ast, {}))


def _goal_choices(goal, emittable=None):
    """Finite positive candidate lists for conjunction, temporal order and alternatives."""
    from itertools import count, islice
    from ..reward import _And, _Or, _Then, _Quantifier, _Not, _Atom, _normalize_name
    from ..observed_reward import _quantifier_domain

    from domiknows.embodiedAgent.quantified import combine, selections

    scopes = count(10000)

    def visit(node, bindings):
        if isinstance(node, (_And, _Then)):
            return combine([visit(x, bindings) for x in node.args])
        if isinstance(node, _Or):
            return list(islice((p for x in node.args for p in visit(x, bindings)), 32))
        if isinstance(node, _Quantifier):
            domain, body = _quantifier_domain(node, goal)
            if node.kind == "exists" and body is node.arg:
                # The manipulation planner filters unrestricted action variables by role.
                return visit(node.arg, {**bindings, node.variable: f"x{next(scopes)}"})
            choices = []
            # Never narrow universal requirements or the verification domain.
            if emittable is not None and node.kind in ("exists", "forn"):
                domain = [x for x in domain if _normalize_name(x) in emittable]
            for group in selections(node.kind, sorted(domain), node.count):
                choices.extend(combine([visit(body, {**bindings, node.variable: x}) for x in group]))
                if len(choices) >= 32:
                    break
            return choices[:32]
        atom = node.arg if isinstance(node, _Not) else node
        if not isinstance(atom, _Atom):
            return []
        args = tuple(_normalize_name(bindings.get(x, x)) for x in atom.args)
        return [((node is atom, _normalize_name(atom.name), args),)]

    return visit(goal.ast, {})


def bind_eai_policy(dfa, vocabulary, context):
    from test_regr.embodied_runtime import bind_native, require_world, reuse_bound
    if find_predicate_monitor(dfa) is not None:
        return reuse_bound("eai", dfa, context)
    if not isinstance(dfa, CompiledEAIPlannerDFA):
        if (context or {}).get("safety_profile") == "safety-integrated":
            raise ValueError("Integrated safety requires a compiled EAI planner")
        require_world("eai")
        return dfa
    from domiknows.generation import bind_contextual_dfa

    context = context or {}
    adapter = EAIAdapter(dfa.world_constraint_bundle, vocabulary, context)
    completion = adapter.executor.planning.completion(adapter.start_state.grounded)
    from domiknows.generation.dfa.core import with_initial_completion

    from domiknows.embodiedAgent.history import proven
    from domiknows.embodiedAgent.obligations import holds
    override = bool(context.get("allow_empty_observed_plan"))
    proof = (adapter.goal_satisfied(adapter.start_state) if adapter.goal is not None
             else proven(completion, override))
    allow_noop = holds("empty_plan", proven=proof,
                       sequence_done=holds("sequence_done", pending_sequence=bool(context.get("task_skill_sequence")),
                                           override=override, goal_bound=adapter.goal is not None),
                       history_met=True, length_met=not dfa.requires_nonempty_plan, pending=False)
    eos = vocabulary.label_for_token(vocabulary.eos_token)
    # EOS-padded batches must recognize the same empty plan as a single EOS.
    grammar = with_initial_completion(dfa, eos, enabled=allow_noop, repeat=True)
    grammar = bind_contextual_dfa(grammar, dfa.generation_graph, context)
    policy = PredicateMonitorDFA(grammar, dfa.constraint_program, adapter)
    if adapter.goal is not None and not adapter.goal.unresolved:
        from domiknows.embodiedAgent.completion import CompletionGuide, ManipulationGoals
        planner = ManipulationGoals(vocabulary, _goal_literals(adapter.goal),
                                    alternatives=_goal_choices(adapter.goal, set(vocabulary.tokens) | set(adapter.aliases.values())), entities=adapter.goal.types,
                                    aliases=adapter.aliases)
        policy.decision_guide = CompletionGuide(policy, vocabulary, lambda s: planner(policy, s))
        policy.decision_guide.planner = planner
        if not adapter.trace_goal:
            policy._reachability.witness_proposal = policy.decision_guide.witness
    return bind_native("eai", policy, vocabulary, dfa.world_constraint_bundle, context)
