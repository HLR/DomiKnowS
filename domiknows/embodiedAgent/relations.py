"""Typed predicates whose first argument identifies the observation context."""
from itertools import count

from domiknows.graph import Concept


_ROLES = count()


def scoped_relation(name, context, **roles):
    """Preserve argument order in the graph and in PredicateEvent keys."""
    relation = Concept(name=name)
    # Each relay builds independent enforce, applies and decided graphs.
    prefix = f"{name}_{next(_ROLES)}"
    relation.has_a(**{f"{prefix}_context": context,
                      **{f"{prefix}_{role}": concept for role, concept in roles.items()}})
    return relation
