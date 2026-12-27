"""DomiKnowS templates over domain-bound predicates, never Python verdicts.

Each instantiation retains its own name, scope and activation. Unknown evidence
is guarded explicitly. A missing guard means an unconditional obligation.
"""
from domiknows.graph.logicalConstrain import andL, ifL, notL, orL


def all_of(terms):
    terms = tuple(terms)
    if not terms:
        raise ValueError("An obligation needs at least one predicate")
    return terms[0] if len(terms) == 1 else andL(*terms)


def requirement(scope, holds, *, known=None, **options):
    """Check one obligation per binding, including predecessor and final facts."""
    return ifL(scope if known is None else andL(scope, known), holds, **options)


def argument_checks(*roles):
    """For each (presence, validity) pair check validity when supplied."""
    return all_of(requirement(present, valid) for present, valid in roles)


def required_argument(present, valid):
    """A mandatory role must be supplied and resolve to an admissible value."""
    return andL(present, valid)


def source_ready(occupied, *, already_done=None, matches=None):
    """Permit an idempotent operation, otherwise require an appropriate source."""
    ready = occupied if matches is None else andL(occupied, matches)
    return ready if already_done is None else orL(already_done, ready)


def accessible_destination(scope, supplied, *, opened, closed=(), evidence=None):
    """Return a guarded access rule's two sides for a domain graph registrar.

    Current-state access rejects any explicit contradiction. History-based
    access requires an opening event only under the supplied history guard.
    """
    if evidence is None:
        if not closed:
            raise ValueError("State-based access requires negative evidence predicates")
        evidence = orL(*opened, *closed)
    allowed = opened[0] if len(opened) == 1 else orL(*opened)
    return andL(*scope, supplied, evidence), all_of([allowed, *(notL(fact) for fact in closed)])


def grounded_requirement(concepts, family, *, active):
    """Instantiate a shared rule with an independent, switchable family name."""
    variable = "requirement"
    def fact(name):
        return concepts.inputs[name](variable)

    if family == "holding":
        known = orL(fact("idempotent"), fact("hand_known"))
        holds = source_ready(fact("held_exists"), already_done=fact("idempotent"),
                             matches=orL(fact("subject_unspecified"), fact("held_matches_subject")))
    elif family == "capacity":
        known = andL(fact("capacity_known"), orL(fact("capacity_zero"), fact("hand_known")))
        conflict = andL(fact("hand_known"), fact("held_exists"), notL(fact("held_matches_subject")))
        holds = andL(fact("capacity_positive"), notL(conflict))
    else:
        known, holds = concepts.known(variable), concepts.holds(variable)
    return requirement(concepts.families[family](variable), holds, known=known,
                       name="grounded__" + family, active=active)
