"""Compile scoped temporal goal revisions over independently observed EAI scenes."""

from domiknows.generation.rule_revision import ExtensionChecks, TraceCheck

from .observed_reward import prepare_versioned_eai_goals, score_observed_eai_goal


def compile_revision(candidate, edit, *, scenes, world_bundle, decoder, max_actions, invariants):
    """Use the native bound decoder and the same SimpleTL evaluator as EAI scoring."""
    if edit.kind not in ("task_goal", "working_goal"):
        raise ValueError("EAI temporal revision requires a SimpleTL goal edit")
    goals = {episode: prepare_versioned_eai_goals(sample, world_bundle=world_bundle,
                                                  rule_revision=candidate, task_scope=edit.scope)[edit.kind]
             for episode, sample in scenes.items()}
    if not goals or any(goal.unresolved for goal in goals.values()):
        raise ValueError("the revised SimpleTL goal must ground in every validation scene")

    def trace(row):
        goal = goals.get(row.ref.episode_id)
        if goal is None or row.before.positive != goal.positive or row.before.negative != goal.negative:
            raise ValueError("trace evidence must match the independently observed scene")
        labels = tuple(token for action in row.actions for token in (action.name, *action.arguments))
        accepts = len(row.actions) <= max_actions and bool(decoder(candidate, labels, goal))
        result = score_observed_eai_goal(labels, goal, world_bundle=world_bundle, rule_revision=candidate)
        verified = result["is_success"]
        return TraceCheck(accepts and verified, verified, accepts and verified)

    return ExtensionChecks(lambda: invariants(candidate), trace=trace)
