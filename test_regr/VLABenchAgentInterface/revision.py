"""Compile a revision through the VLABench decoder, verifier, and skill dispatcher."""

from dataclasses import replace

from domiknows.generation.rule_revision import ExtensionChecks, Outcome, TraceCheck

from .plan_codec import plan_to_tokens
from .training import build_constraint_runtime
from .world_graph import materialize_plan, verify_plan_constraints


def compile_revision(candidate, edit, *, context, max_operations, invariants, native_executor=None):
    entities = context.get("entity_table") or context.get("entities")
    if not entities:
        raise ValueError("VLABench revision requires an observed entity table")
    base = dict(context)
    if edit.kind == "sequence":
        if base.get("rule_task_scope") != edit.scope:
            raise ValueError("VLABench revision requires the matching task scope")
        declared = base.get("task_skill_sequence") or (base.get("planning_facts") or {}).get("required_skill_sequence")
        if declared is None or tuple(declared) != edit.original:
            raise ValueError("VLABench revision requires the authoritative original sequence")
    runtime = build_constraint_runtime(rule_revision=candidate, max_entities=len(entities),
                                       max_operations=max_operations, name_prefix="vlabench_revision")
    world = runtime.world_bundle

    def plan_for(actions):
        plan = []
        for action in actions:
            roles = world.skill_arguments.get(action.name)
            if roles is None or len(roles) != len(action.arguments):
                raise ValueError(f"unbound revision action {action.name!r}")
            plan.append({"name": action.name, "params": dict(zip(roles, action.arguments))})
        return plan

    def evaluate(actions, before):
        facts = dict(base.get("planning_facts") or {})
        initial = {**facts.get("initial_state", {}), "positive": before.positive, "negative": before.negative}
        scene = {**base, "planning_facts": {**facts, "initial_state": initial}}
        policy = runtime.dfa_for("vlabench", scene)
        plan = plan_for(actions)
        labels = [runtime.vocabulary.label_for_token(token) for token in plan_to_tokens(plan, entities, world=world)]
        decoded = policy.accepts(labels)
        root = materialize_plan(plan, entities, world, task_context=scene, policy=policy)
        result = verify_plan_constraints(root, world)
        verified = result is not None and result.score == 1.0
        return TraceCheck(decoded, verified, decoded and len(actions) <= max_operations), policy, plan

    def trace(row):
        return evaluate(row.actions, row.before)[0]

    def skill(row):
        result, policy, (operation,) = evaluate((row.action,), row.before)
        expected_decodable = row.outcome is not Outcome.PRECONDITION_REJECTED
        if result.decoded != result.verified or result.decoded != expected_decodable:
            raise ValueError("VLABench skill decoder and verifier must agree with observed applicability")
        executed = []
        outcome, after = runtime.dispatch_revision_skill(policy, operation, native_executor=native_executor,
                                                         on_step=executed.append)
        return replace(row, outcome=outcome, after=after, steps=tuple(executed))

    if edit.kind in {"working_goal", "task_goal"}:
        raise ValueError("use the EAI SimpleTL compiler for temporal goal revisions")
    if edit.kind == "skill" and edit.definition.steps and native_executor is None:
        raise ValueError("composed VLABench skills require a native execution fixture")
    return ExtensionChecks(lambda: invariants(runtime), skill=skill, trace=trace)
