"""EAI observation and goal bindings."""
from domiknows.embodiedAgent.context import bind_context, field_reader


def eai_context(source=None, *, context=None):
    get = field_reader(source)
    result = {}
    missing = object()
    for key in ("tl_goal", "transition_model", "scene_key", "behavior_initial_graph", "native_support_reset",
                "behavior_graph_observed", "closed_world_predicates", "observed_goal", "observation_entity_aliases",
                "observation_indexed_categories", "require_observed_entities",
                "allow_empty_observed_plan"):
        value = get(key, missing)
        if value is not missing:
            result[key] = value
    result["instruction"] = (
        get("causal_prompt_text")
        or get("instruction_text")
        or get("instruction", get("text", ""))
    )
    result["goal"] = get("goal") or get("tl_goal", "")
    result = bind_context(source, result, context=context)
    if result.get("rule_task_scope"):
        snapshot = result.get("rule_revision")
        definitions = getattr(snapshot, "extensions", None)
        if definitions is not None:
            scope = result["rule_task_scope"]
            revision = definitions.task(scope, "working_goal") or definitions.task(scope, "task_goal")
            if revision is not None:
                original = result.get("tl_goal") or result.get("goal")
                if original == revision.replacement:
                    # Rebinding an already revised context must retain its source.
                    original = result.get("rule_original_goal")
                if revision.original != original:
                    raise ValueError("planner goal revision does not match the original EAI specification")
                result["rule_original_goal"] = original
                result["goal"] = result["tl_goal"] = revision.replacement
    return result
