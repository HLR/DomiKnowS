"""Milestone ordering and completion templates for grounded plans and LC relays."""
from domiknows.graph.logicalConstrain import andL, notL, orL

from .world import all_of, requirement


def obligations(pairs):
    """Every requested milestone needs a witness, even if another one holds."""
    return all_of(requirement(requested, achieved) for requested, achieved in pairs)


def predecessor(rules, name, scope, completed, *, repeated):
    """Check predecessor completion only for the first execution of a step."""
    rules.rule(name, "milestone_order",
               lambda: andL(*scope(), notL(repeated())), completed)


def completion(rules, name, scope, holds, *, known=None):
    """A hard step requires a witness. Final observations may be unknown.

    Build both ordinary and strict views. The relay uses their difference
    to distinguish missing evidence from positive support.
    """
    if known is None:
        rules.rule(name, "goal_completion", scope, holds)
    else:
        rules.rule(name, "goal_completion", scope,
                   lambda: orL(notL(known()), holds()),
                   lambda: andL(known(), holds()))
