"""One context-binding contract for row, nested-context and keyword APIs.

These are observation fields consumed by the existing domain graphs, not new
rules. Explicit context values (including empty sets and None) take precedence.
Targets/demonstration trajectories are not copied into policy context.
"""

from collections.abc import Mapping

KNOWLEDGE_CONTEXT_FIELDS = (
    "planning_facts",
    "safety_metadata",
    "simulator_snapshot",
    "rule_revision",
    "rule_task_scope",
    "rule_original_goal",
    "research_config",
    "research_matched",
    "visible_entities",
    "object_candidates",
    "task_target_container",
    "task_target_entity",
    "task",
    "task_name",
    "task_skill_sequence",
    "min_operations",
    "required_skills",
    "press_answer",
    "scene_bound",
    "chosen_patterns",
    "visibility_complete",
    "predicted_task",
    "planning_interface",
    "episode_id",
    "generation_entity_types",
    "semantic_action_permissions",
    "entities",
    "entity_table",
    "observation_mode",
    "ground_complex",
)


def field_reader(source):
    get = (
        source.get
        if isinstance(source, Mapping)
        else lambda key, default=None: getattr(source, key, default)
    )
    return get


def bind_context(source, defaults=None, *, fields=KNOWLEDGE_CONTEXT_FIELDS, context=None):
    """Select public observations, retaining explicit empty and null overrides."""
    get = field_reader(source)
    missing = object()
    result = {}
    for key in fields:
        value = get(key, missing)
        if value is not missing:
            result[key] = value
    result.update(defaults or {})
    nested = get("planner_context")
    if isinstance(nested, Mapping):
        result.update(nested)
    if context is not None:
        if not isinstance(context, Mapping):
            raise TypeError("planner context must be a mapping")
        result.update(context)
    for key in ("operation_sequence", "reference_plan", "action_trajectory", "target_action_tokens",
                "target_action_labels", "target_plan_labels",
                "future_observations", "evaluator_conditions"):
        result.pop(key, None)
    return result
