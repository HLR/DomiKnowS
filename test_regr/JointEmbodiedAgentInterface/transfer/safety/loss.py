"""Independent per-reset advantage and policy gradient for verified costs."""

from collections import defaultdict
import math


OBJECTIVE = "verified-violation-count-zero-prior-v1"


def check_weight(weight, profile, optimizer):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("planner safety weight must be finite and nonnegative")
    if weight and profile is None:
        raise ValueError("positive planner safety weight requires --planner-safety-profile")
    if profile is not None and optimizer != "reinforce":
        raise ValueError("planner safety audit is supported by the source REINFORCE recipe")


def advantages(rows):
    """Center verified violation counts against peers and one zero-cost prior."""
    totals = defaultdict(int)
    counts = defaultdict(int)
    costs = []
    for row in rows:
        audit = row["safety"]
        cost = audit["cost"]
        if cost is not None and (type(cost) is not int or cost not in (0, 1)):
            raise ValueError("invalid safety audit status")
        if cost == 1:
            # Older binary-only audits establish at least one violation.
            cost = max(1, sum(check["origin"] == "plan" and check["status"] == "violated"
                              for check in audit.get("checks", ())))
        costs.append(cost)
        if cost is not None:
            totals[row["episode_id"]] += cost
            counts[row["episode_id"]] += 1
    result = []
    for row, cost in zip(rows, costs, strict=True):
        identity = row["episode_id"]
        # Exclude the current draw. The fixed prior contributes zero to the
        # numerator and one to the denominator, even without a known peer.
        result.append(0.0 if cost is None else cost - (totals[identity] - cost) / counts[identity])
    return result


def policy_loss(logprob, advantage, weight, count, importance_ratio=1.0):
    # Costs and the replay importance ratio are observed Python scalars.
    return logprob * (advantage * weight * importance_ratio / count)
