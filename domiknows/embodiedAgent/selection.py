"""Comparable stage-one metrics for native embodied planners."""


def observed_success(item, labels, vocabulary, world, legacy):
    if not item.get("tl_goal") or world is None:
        return float(legacy)
    from test_regr.EmbodiedAgentInterface.observed_reward import (
        prepare_observed_eai_goal, score_observed_eai_goal,
    )
    inputs = {k: item.get(k) for k in (
        "tl_goal", "transition_model", "scene_key", "behavior_initial_graph")}
    goal = prepare_observed_eai_goal(inputs, world_bundle=world)
    result = score_observed_eai_goal(labels, goal, vocabulary, world_bundle=world)
    return float(result["is_success"] and not result.get("unresolved"))


def plan_similarity(predicted, reference):
    """Normalized edit similarity over unpadded labels, including EOS."""
    row = list(range(len(reference) + 1))
    for i, label in enumerate(predicted, 1):
        prev, row = row, [i]
        for j, target in enumerate(reference, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + int(label != target)))
    return 1. - row[-1] / max(1, len(predicted), len(reference))


def validation_ce(logits, labels, eos):
    """Unmasked teacher-forced validation cross entropy through the first EOS."""
    import torch
    import torch.nn.functional as F
    labels = labels.to(device=logits.device, dtype=torch.long).flatten()
    previous = labels.eq(int(eos)).long().cumsum(0) - labels.eq(int(eos)).long()
    keep = previous == 0
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1])[keep].float(), labels[keep])


def checkpoint_key(score, loss, *, visual=None, valid=1.0):
    """Prioritize balanced goal completion, then complete plan reproduction."""
    success = float(score.get("observed_success", score.get("goal_success", score.get("gt_state_success", 0))))
    other = success if visual is None else float(visual)
    # Require syntactic validity as well as goal and visual performance.
    validity = float(valid)
    exact = float(score.get("exact_sequence", 0))
    # Reduce sensitivity to one validation example while keeping goal
    # satisfaction and validity lexicographically ahead of reproduction.
    quality = .8 * exact + .2 * float(score.get("plan_similarity", exact))
    return (min(success, other, validity), (success + other + validity) / 3,
            quality, exact, float(valid),
            float(score.get("goal_recall", score.get("gt_state_recall", 0))),
            -float(loss if loss is not None else float("inf")))
