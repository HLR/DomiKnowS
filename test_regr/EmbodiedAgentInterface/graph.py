"""EAI token concepts and readable DomiKnowS generation constraints.

Plans start with an action. Object-taking actions are followed by an object;
objects and zero-argument actions are followed by another action or the end
label. Task facts additionally restrict entity-changing actions and cleaning.
Compilation and contextual observation binding use domiknows.generation.
"""

from __future__ import annotations

from test_regr.EmbodiedAgentInterface.dataset import ACTION_VOCAB, EOS_TOKEN, entity_type_for_token


def _disjunction(calls, orL):
    return calls[0] if len(calls) == 1 else orL(*calls)


def _apply_default_constraints(bundle, max_steps, required_tokens, forbidden_tokens):
    """Sequence boundaries, length, required labels and forbidden labels."""
    from domiknows.embodiedAgent.sequence import occurrence, plan_frame

    ctx = bundle.context
    plan_frame(ctx, bundle.vocabulary.eos_token, max(0, int(max_steps) - 1),
               closure_name="end_labels_are_closed", budget_name="plan_token_limit")
    for token, count in (required_tokens or {}).items():
        occurrence(ctx.token_value(token, "position"), count, "required_token__" + token, minimum=True)
    for token in forbidden_tokens or ():
        occurrence(ctx.token_value(token, "position"), 0, "forbidden_token__" + token)


def _transition_constraint(ctx, triggers, allowed, variable):
    """Build one graph LC for an immediate-successor token-set rule."""
    from domiknows.embodiedAgent.sequence import one_of, successors

    trigger_calls = [
        ctx.token_value(token, f"{variable}_trigger_{index}", path=(variable, ctx.first_token))
        for index, token in enumerate(triggers)
    ]
    allowed_calls = [
        ctx.token_value(token, f"{variable}_allowed_{index}", path=(variable, ctx.second_token))
        for index, token in enumerate(allowed)
    ]
    return successors(ctx, variable, [(one_of(trigger_calls), one_of(allowed_calls))])


def _add_action_sequence_constraints(
    graph,
    bundle,
    action_sequence_tokens,
    object_tokens,
    action_object_constraint_tokens,
):
    """Declare the complete EAI plan language as graph logical constraints."""
    from domiknows.generation import mark_for_dfa
    from domiknows.graph.logicalConstrain import andL

    known = set(bundle.vocabulary.tokens)
    actions = tuple(token for token in action_sequence_tokens if token in known)
    zero_argument = tuple(token for token in actions if token in {"sleep", "standup"})
    requiring_objects = tuple(token for token in actions if token not in zero_argument)
    objects = tuple(token for token in object_tokens if token in known)
    if not actions:
        return
    ctx = bundle.context
    with graph:
        from domiknows.embodiedAgent.sequence import initial
        start = initial(ctx, (
            ctx.token_value(token, f"start_token_{i}", path=("start", ctx.sequence_start_token))
            for i, token in enumerate(actions)
        ))
        start.name = "plan_starts_with_action"
        mark_for_dfa(start)
        transitions = []
        if requiring_objects and objects:
            transitions.append(
                _transition_constraint(ctx, requiring_objects, objects, "requires_object")
            )
        if objects:
            transitions.append(
                _transition_constraint(
                    ctx,
                    objects,
                    (*actions, bundle.vocabulary.eos_token),
                    "after_object",
                )
            )
        if zero_argument:
            transitions.append(
                _transition_constraint(
                    ctx,
                    zero_argument,
                    (*actions, bundle.vocabulary.eos_token),
                    "after_zero_argument",
                )
            )
        for index, (action, compatible_objects) in enumerate(
            sorted(action_object_constraint_tokens.items())
        ):
            valid_objects = tuple(token for token in compatible_objects if token in objects)
            if action in requiring_objects and valid_objects:
                transitions.append(
                    _transition_constraint(ctx, (action,), valid_objects, f"compatible_{index}")
                )
        if transitions:
            sequence = transitions[0] if len(transitions) == 1 else andL(*transitions)
            sequence.name = "action_argument_sequence"
            mark_for_dfa(sequence)


def _add_contextual_generation_constraints(
    graph,
    bundle,
    object_tokens,
    action_sequence_tokens,
    action_object_constraint_tokens,
):
    """Require available task entities and evidence that cleaning is relevant.

    Contextual markers bind observations from the current example. The formulas
    determine enforcement. These Boolean concepts have no ordinary solver
    sensor, so these two LCs are enforced by the bound generation DFA.
    """
    from domiknows.generation import mark_for_contextual_dfa
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import ifL, orL

    ctx = bundle.context
    known = set(bundle.vocabulary.tokens)
    guarded_objects = tuple(token for token in object_tokens if token in known)
    entity_actions = tuple(
        sorted(token for token in action_object_constraint_tokens if token in known)
    )

    with graph:
        if guarded_objects and entity_actions:
            # Entity types come from the task's transition-model object list.
            # Navigation landmarks remain permitted outside that list.
            entity_available = bundle.token(name="eai_task_entity_available")
            edge_variable = "task_entity_edge"
            action_predicate = _disjunction(
                [
                    ctx.token_value(
                        token,
                        f"task_entity_action_{index}",
                        path=(edge_variable, bundle.first_token),
                    )
                    for index, token in enumerate(entity_actions)
                ],
                orL,
            )
            object_predicate = _disjunction(
                [
                    ctx.token_value(
                        token,
                        f"task_entity_object_{index}",
                        path=(edge_variable, bundle.second_token),
                    )
                    for index, token in enumerate(guarded_objects)
                ],
                orL,
            )

            from domiknows.embodiedAgent.world import argument_checks
            object_exists_lc = ifL(
                ctx.is_before_rel(edge_variable),
                ifL(
                    action_predicate,
                    argument_checks((object_predicate, entity_available(
                        "task_entity_object", path=(edge_variable, bundle.second_token)
                    ))),
                ),
                active=False,
                name="generated_object_exists_in_task_world",
            )

            # For example, bathtub_35 is available when the task lists bathtub.
            mark_for_contextual_dfa(
                object_exists_lc,
                context_key="generation_entity_types",
                token_to_value={token: entity_type_for_token(token) for token in guarded_objects},
                vocabulary=bundle.vocabulary,
                name="generated_object_exists_in_task_world",
                # Some external/custom EAI rows omit a transition model.
                allow_missing_context=True,
                trigger_tokens=entity_actions,
            )

        if "clean" in action_sequence_tokens and "clean" in known:
            # Relevance is declared in utils/task_knowledge.py and grounded
            # from task text and goals, excluding the reference action plan.
            task_action_permitted = Concept(name="eai_task_action_permitted")
            from domiknows.embodiedAgent.world import requirement
            clean_relevant_lc = requirement(
                ctx.token_value("clean", "clean_action"),
                task_action_permitted("clean_action"),
                active=False,
                name="generated_semantic_action_is_task_relevant",
            )

            # An empty permission set forbids cleaning.
            mark_for_contextual_dfa(
                clean_relevant_lc,
                context_key="semantic_action_permissions",
                token_to_value={"clean": "clean"},
                vocabulary=bundle.vocabulary,
                name="generated_semantic_action_is_task_relevant",
                allow_missing_context=False,
            )


def create_generation_graph(
    max_steps=8,
    required_tokens=None,
    forbidden_tokens=None,
    vocab=None,
    object_tokens=None,
    action_tokens=None,
    action_sequence_tokens=None,
    openable_object_tokens=None,
    action_object_constraint_tokens=None,
    enforce_action_object=True,
    enforce_action_object_constraints=True,
):
    from domiknows.generation import GenerationEncoder

    vocab = tuple(vocab or ACTION_VOCAB)
    required_tokens = dict(required_tokens or {})
    forbidden_tokens = tuple(dict.fromkeys(forbidden_tokens or ()))
    configured = set(required_tokens).union(forbidden_tokens)
    unknown = configured.difference(vocab)
    if unknown:
        raise ValueError(f"Unknown EAI constraint tokens: {sorted(unknown)}")
    if EOS_TOKEN in configured:
        raise ValueError("EAI token counts apply to plan tokens before EOS")
    if any(type(n) is not int or n < 1 for n in required_tokens.values()):
        raise ValueError("Required EAI token counts must be positive integers")
    if required_tokens.keys() & set(forbidden_tokens):
        raise ValueError("An EAI token cannot be both required and forbidden")
    if sum(required_tokens.values()) > max(0, max_steps - 1):
        raise ValueError("Required EAI token counts exceed the plan budget before EOS")
    object_tokens = tuple(object_tokens or ())
    action_tokens = tuple(action_tokens or ())
    action_sequence_tokens = tuple(action_sequence_tokens or action_tokens)
    openable_object_tokens = tuple(openable_object_tokens or ())
    action_object_constraint_tokens = dict(action_object_constraint_tokens or {})
    if openable_object_tokens:
        action_object_constraint_tokens.setdefault("open", openable_object_tokens)

    encoder = GenerationEncoder(
        vocab=list(vocab),
        eos_token=EOS_TOKEN,
        graph_name="eai_generation_graph",
    )
    graph, bundle = encoder.build_graph()

    with graph:
        _apply_default_constraints(
            bundle,
            max_steps=max_steps,
            required_tokens=required_tokens or {},
            forbidden_tokens=forbidden_tokens or [],
        )

    if enforce_action_object:
        _add_action_sequence_constraints(
            graph,
            bundle,
            action_sequence_tokens,
            object_tokens,
            action_object_constraint_tokens if enforce_action_object_constraints else {},
        )
    _add_contextual_generation_constraints(
        graph,
        bundle,
        object_tokens,
        action_sequence_tokens,
        action_object_constraint_tokens,
    )
    return graph, bundle


# Backward-compatible alias for older imports in this folder.
def create_graph(max_steps=8):
    return create_generation_graph(max_steps=max_steps)
