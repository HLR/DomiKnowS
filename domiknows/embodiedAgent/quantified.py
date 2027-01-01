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
    raw = [sum(choice, ()) for choice in islice(product(*rotated), 32)]
    # Counted clauses in both directions must agree on the same edges.
    # Choose one entire alternative per clause, retaining multi-item counts.
    if len(rotated) < 2 or not any(len(g) > 1 for g in rotated):
        return raw
    if any(not isinstance(literal, tuple) or len(literal) != 3
           for variants in rotated for variant in variants for literal in variant):
        return raw
    # A complete choice may not add any extra edge in a counted domain.
    domains = [set().union(*variants) for variants in rotated]
    candidates = []
    remaining = 2048

    def assign(index, chosen, destinations):
        nonlocal remaining
        if index == len(rotated):
            edges = set(chosen)
            if all(not variants or any((edges & domain) == set(variant) for variant in variants)
                   for domain, variants in zip(domains, rotated)):
                candidates.append(chosen)
            return
        for group in rotated[index]:
            if remaining <= 0 or len(candidates) >= 8:
                return
            remaining -= 1
            targets = destinations.copy()
            for positive, name, args in group:
                if not positive or len(args) != 2 or name not in ("inside", "ontop", "nextto", "next_to"):
                    continue
                obj, receiver = args
                if obj == receiver or targets.setdefault((name, obj), receiver) != receiver:
                    break
            else:
                assign(index + 1, chosen + group, targets)

    assign(0, (), {})
    return list(dict.fromkeys(candidates + raw))


def consistent_placements(literals):
    """Offer one destination per object before trying the original assignment.

    Reverse counting clauses can nominate the same item again. This is only
    a proposal ordering heuristic. The monitor enforces all counts together.
    """
    used = set()
    for pos, name, args in literals:
        if pos and name == "inside" and len(args) == 2:
            if args[0] in used:
                continue
            used.add(args[0])
        yield pos, name, args


def bind_scopes(literals, entities, facts):
    """Ground separate existential scopes independently from observed roles."""
    roles = {}
    for _, action, args in literals:
        for x in args:
            if x.startswith("x") and x[1:].isdigit():
                roles.setdefault(x, set()).add(action)
    if len(roles) < 2:
        yield literals
        return
    domains = []
    for variable, actions in roles.items():
        candidates = []
        for obj in entities:
            if obj.rsplit("_", 1)[0] in {"character", "floor", "wall", "ceiling", "bathroom",
                                       "bedroom", "dining_room", "living_room", "kitchen", "home_office", "hallway"}:
                continue
            if "grab" in actions and ("grabbable", obj) not in facts:
                continue
            if "read" in actions and not obj.startswith(("book_", "novel_", "newspaper_", "magazine_")):
                continue
            candidates.append(obj)
        if actions & {"wash", "rinse", "wipe", "scrub"}:
            # Missing affordance metadata is common in VirtualHome. A wash
            # target can be fixed and distinct from the grabbed cleaning tool.
            known = [x for x in candidates if ("washable", x) in facts]
            candidates = known or [x for x in candidates if ("pourable", x) not in facts]
            candidates.sort(key=lambda x: (
                x.rsplit("_", 1)[0] not in {"plate", "bowl", "dish", "hands_both", "glass", "cup"},
            ))
        if "pour" in actions:
            source = any(n == "pour" and args[0] == variable for _, n, args in literals)
            receivers = {args[-1] for pos, n, args in literals
                         if pos and n in {"inside", "ontop"} and len(args) == 2}
            candidates.sort(key=lambda x: (
                (not x.startswith("water_"), ("pourable", x) not in facts)
                if source else (x not in receivers, ("container", x) not in facts)
            ))
        domains.append(candidates)
    for values in islice(product(*domains), 32):
        bindings = dict(zip(roles, values))
        yield tuple((p, n, tuple(bindings.get(x, x) for x in args)) for p, n, args in literals)
