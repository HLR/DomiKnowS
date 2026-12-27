"""EAI action adapter for the shared predicate compiler and grounded state.

Only public scene observations and explicit planning facts initialize decoding. The
reference-derived PreparedEAIGoal state is deliberately not an input.
"""

from dataclasses import dataclass, replace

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
    return entity in entities or (instance is not None and category in indexed_categories)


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
    return len(args) == 2 and dict(holdings).get(hand) not in args


def observed_arguments(action, entity, entities, categories, facts):
    """Resolve a serialized argument against the scene at this step."""
    if action.endswith("_nextto_ontop"):
        pairs = [(first, entity[len(first)+1:]) for first in entities
                 if entity.startswith(first + "_") and entity[len(first)+1:] in entities]
        if len(pairs) == 1:
            return pairs[0]
    parent, sep, index = entity.rpartition("_part_")
    if sep and index in {"0", "1"} and parent in entities:
        return (entity,) if ("sliced", parent) in facts else None
    if observed_entity_allowed(entity, entities, categories):
        return (entity,)
    return None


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
        holdings = dict(initial.holdings)
        for f in initial.facts.positive:
            if len(f) == 3 and f[0] in ("holds_lh", "holds_rh"):
                hand = "left" if f[0] == "holds_lh" else "right"
                if hand in holdings and holdings[hand] != f[2]:
                    raise ValueError("contradictory hand observations")
                holdings[hand] = f[2]

        def signed(facts):
            yes, no = set(), set(facts.negative)
            for f in facts.positive:
                if f[0].startswith("not_"):
                    no.add((f[0][4:], *f[1:]))
                else:
                    yes.add(f)
            for f in tuple(yes):
                if f[0] == "closed":
                    no.add(("open", *f[1:]))
                if f[0] == "open":
                    no.add(("closed", *f[1:]))
            return FactState(frozenset(yes), frozenset(no))

        self.signed = signed
        observed = signed(initial.facts)
        for hand, obj in holdings.items():
            predicate = "holds_lh" if hand == "left" else "holds_rh"
            if obj is not None and observed.truth((predicate, "character", obj)) is False:
                raise ValueError("contradictory held-object observations")
            if hand in dict(initial.holdings) and any(
                len(f) == 3 and f[0] == predicate and f[2] != obj for f in observed.positive
            ):
                raise ValueError("contradictory held-object observations")
        observed = observed.update(
            (
                ("holds_lh" if hand == "left" else "holds_rh", "character", obj)
                for hand, obj in holdings.items()
                if obj is not None
            )
        )
        self.planning = replace(
            self.planning,
            initial=replace(initial, facts=observed, holdings=tuple(sorted(holdings.items()))),
            goals=signed(self.planning.goals),
            preserve=signed(self.planning.preserve),
        )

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
        if explicit and explicit not in holdings.values():
            raise ValueError("Command source is not held")
        if name == "pour":
            from .effect_runtime import pour_source

            source = explicit or pour_source(state.facts.positive, entity)
            hand = "left" if source and holdings.get("left") == source else "right"
        if hand is None:
            hand = (
                ("right" if holdings.get("right") is None else "left")
                if grasp
                else next(
                    (
                        h
                        for h in ("right", "left")
                        if entity is not None and holdings.get(h) == entity
                    ),
                    next((h for h in ("right", "left") if holdings.get(h) is not None), "right"),
                )
            )
        transfer = "transfer_contents" in name
        relation = _placement_relation(name)
        if name.endswith("_nextto_ontop") and len(args) == 2:
            entity = args[1]
        destination = entity if relation or name == "pour" else None
        if relation and name in {"put", "putback", "putin", "puton", "putontop"}:
            from .effect_runtime import placement_source
            selected = explicit or placement_source(name, holdings, entity, _side_for_action(name))
            if selected:
                hand = next(h for h, obj in holdings.items() if obj == selected)
                from ..reward import _entities_match
                if name == "puton" and entity and _entities_match(selected, entity):
                    destination = "character"
        subject = holdings.get(hand) if destination is not None else entity
        water = name == "pour" and subject and subject.rsplit("_", 1)[0] == "water"
        release = bool(water or (relation and not transfer)) or any(
            word in name for word in ("release", "realease", "drop", "putobjback")
        )
        already = bool(
            relation
            and destination
            and any(
                len(f) == 3 and f[0] == relation and f[2] == destination
                for f in state.facts.positive
            )
        )
        if release and not relation and entity is not None:
            already = any(
                len(f) == 3
                and f[0] in {"inside", "nextto", "ontop", "onfloor", "under"}
                and f[1] == entity
                for f in state.facts.positive
            )
        capabilities = []
        if grasp:
            capabilities.append((subject, "graspable"))
        if name in ("open", "close"):
            capabilities.append((subject, "openable"))
        if name == "pour":
            capabilities.append((subject, "pourable"))
        observational = name in {"find", "lookat", "watch", "turnto", "read", "pointat"}
        op = Operation(
            name,
            subject,
            destination,
            hand,
            grasp=grasp,
            requires_held=bool(relation) or release or name == "pour",
            release=release,
            affordances=tuple(capabilities),
            writes=() if observational else tuple(x for x in (subject, destination) if x),
            relation=relation,
            idempotent=already,
            container_required=relation == "inside",
            preconditions=(("open", destination),) if relation == "inside" else (),
        )
        source = set(state.facts.positive)
        for h, obj in state.holdings:
            if obj is not None:
                source.add(("holds_lh" if h == "left" else "holds_rh", "character", obj))
        if transfer:
            # Transfer the vessel's contents. The vessel remains in hand.
            predicted = {("inside", fact[1], destination)
                         if len(fact) == 3 and fact[0] == "inside" and fact[2] == subject
                         else fact for fact in source}
        else:
            predicted = apply_observed_action(_ActionEvent(name, args), source, world_bundle=self.world)
        if name == "find" and entity:
            predicted.add(("nextto", "character", entity))
        if grasp and subject:
            predicted = {f for f in predicted if not (
                f[0] in {"nextto", "touching", "under", "onfloor"} and subject in f[1:])}
        if relation in {"nextto", "under"} and subject and destination:
            # EvolvingGraph uses the target's support, or the floor itself.
            if destination.startswith("room_floor_"):
                predicted.add(("onfloor", subject, destination))
            else:
                predicted.update((f[0], subject, f[2]) for f in source
                                 if len(f) == 3 and f[1] == destination
                                 and f[0] in {"inside", "ontop", "onfloor"})
        if subject and (relation == "nextto" or name.endswith("_nextto_ontop")):
            predicted.add(("nextto", args[0], subject))
        if self.context.get("behavior_graph_observed") and relation == "ontop":
            # The benchmark graph has no Touching edges. A support alone
            # is insufficient to synthesize a measured contact.
            predicted.discard(("touching", subject, destination))
        if name == "toggle_on" and entity and entity.startswith("dishwasher_"):
            contents = {f[1] for f in source if len(f) == 3 and f[0] == "inside" and f[2] == entity}
            predicted.difference_update(f for f in source if f[0] in {"dusty", "stained"} and f[1] in contents)
        if name == "slice" and entity:
            predicted.update((f[0], entity + suffix, *f[2:])
                             for f in tuple(predicted) if len(f) >= 2 and f[1] == entity
                             for suffix in ("_part_0", "_part_1"))
        predicted_signed = self.signed(FactState(frozenset(predicted)))
        positive = predicted_signed.positive - source
        negative = (source - predicted_signed.positive) | predicted_signed.negative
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
            revised_precondition=revision,
            holding_fact=lambda hand, obj: (
                "holds_lh" if hand == "left" else "holds_rh",
                "character",
                obj,
            ),
            clear_relations=tuple(
                (r, subject)
                for r in ("inside", "ontop", "under", "onfloor")
                if subject and (grasp or (relation and not transfer))
            ),
            preserve_clear_facts=preserve_location,
        )
        values = {"operation": True, **observations(checks)}
        values.update({"action:" + action: name == action for action in self.world.actions})
        from .world_facts import precondition_observations

        values.update(
            {
                "fact:" + key: value
                for key, value in precondition_observations(
                    name,
                    args,
                    source,
                    self.context["generation_entity_types"],
                    source_known=hand in holdings,
                    selected_hand=hand,
                    negative=state.facts.negative,
                ).items()
            }
        )
        for kind in self.world.precondition_concepts:
            _applicable, satisfied = _precondition_status(
                kind, name, args, source, (self.context.get("generation_entity_types") or ())
            )
            if (
                kind in {"placement_source_ready", "release_source_ready", "pour_source_ready"}
                and hand not in holdings
            ):
                satisfied = (
                    True  # Unknown source state is separately reported, not fabricated as empty.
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
        states = [facts for facts, _ in state.history] + [state.grounded.facts.positive]
        goal = goal_with_entities(self.goal, state.extra_entities)
        return goal is not None and all(observed_goal_outcomes(goal, states, events, self.world))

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
        from domiknows.embodiedAgent.guidance import physically_possible, placement_receipts
        from ..reward import _side_for_action
        if args and not physically_possible(
                args[0], _side_for_action(state.pending), state.grounded, placed=state.placed,
                release=self.check_release and state.pending.endswith(("_release", "_realease")),
                contact=state.pending in {"switchon", "switchoff", "touch"}):
            return None
        successor, checks, values, operation = self.executor.advance(
            state.grounded, state.pending, args, include_operation=True)
        placed = placement_receipts(state.placed, state.grounded, successor, operation)
        history = state.history
        if self.trace_goal:
            from ..reward import _ActionEvent

            history += ((state.grounded.facts.positive, _ActionEvent(state.pending, state.args)),)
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


def _goal_choices(goal):
    """Finite positive candidate lists for conjunction, temporal order and alternatives."""
    from itertools import islice, product
    from ..reward import _And, _Or, _Then, _Quantifier, _Not, _Atom, _normalize_name
    from ..observed_reward import _quantifier_domain

    from domiknows.embodiedAgent.quantified import combine, selections

    def visit(node, bindings):
        if isinstance(node, (_And, _Then)):
            return combine([visit(x, bindings) for x in node.args])
        if isinstance(node, _Or):
            return list(islice((p for x in node.args for p in visit(x, bindings)), 32))
        if isinstance(node, _Quantifier):
            domain, body = _quantifier_domain(node, goal)
            if node.kind == "exists" and body is node.arg:
                # The manipulation planner filters unrestricted action variables by role.
                return visit(node.arg, bindings)
            choices = []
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

    allow_noop = bool(context.get("allow_empty_observed_plan")) or bool(
        completion.applicable
        and completion.satisfied is True
        and not completion.missing
        and not context.get("task_skill_sequence")
    )
    if adapter.goal is not None:
        allow_noop = adapter.goal_satisfied(adapter.start_state) and not context.get("task_skill_sequence")
    eos = vocabulary.label_for_token(vocabulary.eos_token)
    # EOS-padded batches must recognize the same empty plan as a single EOS.
    grammar = with_initial_completion(dfa, eos, enabled=allow_noop and not dfa.requires_nonempty_plan, repeat=True)
    grammar = bind_contextual_dfa(grammar, dfa.generation_graph, context)
    policy = PredicateMonitorDFA(grammar, dfa.constraint_program, adapter)
    if adapter.goal is not None and not adapter.goal.unresolved:
        from domiknows.embodiedAgent.completion import CompletionGuide, ManipulationGoals
        planner = ManipulationGoals(vocabulary, _goal_literals(adapter.goal),
                                    alternatives=_goal_choices(adapter.goal), entities=adapter.goal.types,
                                    aliases=adapter.aliases)
        policy.decision_guide = CompletionGuide(policy, vocabulary, lambda s: planner(policy, s))
        if not adapter.trace_goal:
            policy._reachability.witness_proposal = policy.decision_guide.witness
    return bind_native("eai", policy, vocabulary, dfa.world_constraint_bundle, context)
