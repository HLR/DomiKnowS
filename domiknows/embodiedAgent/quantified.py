"""Bounded candidate generation only. The original formula certifies each candidate."""
from itertools import combinations, islice, product


def selections(kind, domain, count=None):
    if kind == "forall":
        yield tuple(domain)
    elif kind in {"exists", "forn"}:
        n = 1 if kind == "exists" else count
        if isinstance(n, int) and 0 <= n <= len(domain):
            yield from islice(combinations(domain, n), 32)


def combine(groups):
    # Rotate first choices to distribute one-to-one assignments across receivers.
    rotated = []
    for i, group in enumerate(groups):
        if not group:
            return []
        offset = i % len(group)
        rotated.append(group[offset:] + group[:offset])
    return [sum(choice, ()) for choice in islice(product(*rotated), 32)]
