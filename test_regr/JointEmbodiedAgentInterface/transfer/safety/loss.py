"""Independent per-reset advantage and policy gradient for verified costs."""

from collections import defaultdict
import math


def check_weight(weight, profile, optimizer):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("planner safety weight must be finite and nonnegative")
    if weight and profile is None:
        raise ValueError("positive planner safety weight requires --planner-safety-profile")
    if profile is not None and optimizer != "reinforce":
        raise ValueError("planner safety audit is supported by the source REINFORCE recipe")


def advantages(rows):
    """Leave out the current draw, using only known costs on the same reset."""
    groups = defaultdict(list)
    costs = []
    for row in rows:
        cost = row["safety"]["cost"]
        if cost is not None and (type(cost) is not int or cost not in (0, 1)):
            raise ValueError("invalid binary safety cost")
        costs.append(cost)
        if cost is not None:
            groups[row["episode_id"]].append(cost)
    result = []
    for row, cost in zip(rows, costs, strict=True):
        group = groups[row["episode_id"]]
        result.append(0.0 if cost is None or len(group) < 2 else cost - (sum(group) - cost) / (len(group) - 1))
    return result


def policy_loss(logprob, advantage, weight, count, importance_ratio=1.0):
    # Costs and the replay importance ratio are observed Python scalars.
    return logprob * (advantage * weight * importance_ratio / count)
