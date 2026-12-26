"""Source requirements shared by action preconditions and grounded planning."""
from domiknows.graph.logicalConstrain import andL, orL


def source_ready(occupied, *, already_done=None, matches=None):
    ready = occupied if matches is None else andL(occupied, matches)
    return ready if already_done is None else orL(already_done, ready)


def eligible_source(fact):
    """Either-hand actions have no repeat exemption."""
    from domiknows.graph.logicalConstrain import notL
    return orL(
        andL(fact("either_hand"), orL(fact("left_hand_occupied"), fact("right_hand_occupied"))),
        andL(notL(fact("either_hand")), source_ready(
            fact("selected_hand_occupied"),
            already_done=orL(fact("matching_placement_exists"), fact("matching_release_relation_exists")))))


def exact_placement(facts, relation, subject, destination, *, neighbor=None):
    """A missing source never acts as a wildcard. Compound actions bind both targets."""
    from .transitions import decide
    return decide("repeat", source_bound=subject is not None, destination_bound=destination is not None,
                  exact_tuple=(relation, subject, destination) in facts, compound=neighbor is not None,
                  neighbor_tuple=("nextto", subject, neighbor) in facts)


def matches_source(held, requested):
    """Project the same occupied-and-matching branch used by grounded holding."""
    from .transitions import decide
    return decide("holding", already=False, occupied=held is not None,
                  unspecified=requested is None, matches=held == requested)


def admissible(obj, requested, destination, transfer):
    from .obligations import holds
    return holds("all", a=matches_source(obj, requested),
                 b=holds("distinct", transfer=transfer, same=obj == destination))


def choose_source(candidates, destination, preferred=(), *, transfer=True):
    """Project the unique undominated binding. Input order is the hand priority."""
    from .obligations import holds, some
    rows = [(obj, admissible(obj, None, destination, transfer), obj in preferred)
            for obj in candidates]
    for i, (obj, eligible, favored) in enumerate(rows):
        dominated = some(holds("outranks", other_eligible=other_ok, other_preferred=other_favored,
                               preferred=favored, earlier=j < i)
                         for j, (_, other_ok, other_favored) in enumerate(rows))
        if holds("preferred", eligible=eligible, dominated=dominated):
            return obj
    return None
