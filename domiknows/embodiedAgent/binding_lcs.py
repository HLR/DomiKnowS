"""Finite role, truth and completion projections used by both planning adapters."""
from domiknows.graph.logicalConstrain import andL, orL, notL, ifL
from .obligations import every, some, holds


def declare_bindings(rule, f):
    rule("occurs", andL(f("in_scope"), f("matches")))
    rule("absent", andL(f("complete"), notL(f("occurred"))))
    rule("known_atom", orL(f("positive"), f("negative"), f("closed_world")))
    rule("negative_atom", andL(notL(f("positive")), orL(f("negative"), f("closed_world"))))
    rule("scope", andL(f("inside_interval"), orL(f("event_scope"), f("final"))))
    rule("binding_ready", ifL(andL(f("requires_subject"), f("occupied")), f("bound")),
         permission=True)
    rule("unique_owner", andL(f("candidate"), notL(f("competitor"))))
    rule("preferred_destination", andL(f("available"), notL(f("more_specific"))))
    rule("cycle_free", notL(andL(f("reachable"), f("same"))), permission=True)
    rule("path", orL(f("direct"), andL(f("first_leg"), f("second_leg"))))
    rule("spatial_match", orL(f("direct"), andL(f("symmetric"), f("reverse"))))
    rule("alias_match", orL(f("identical"), andL(f("component"), f("belongs"))))
    rule("self_transfer", andL(f("destination"), f("same"),
                              orL(f("placement"), f("push"), f("named"))))
    rule("fixture_pick", andL(f("pick"), f("named"), f("static")))
    rule("repeat_pick", andL(f("pick"), f("named"), f("visited"), notL(f("reusable"))))
    rule("wrong_destination", andL(f("destination"), f("expected"), notL(f("matches"))))
    rule("blocked_container", andL(f("placement"), f("destination"), f("enclosed"),
                                   notL(f("opened")), orL(notL(f("supplied")), f("denied"), f("closed"))))
    rule("history_complete", andL(f("length_met"), f("all_seen")))
    rule("schema_complete", orL(notL(f("specified")), f("waiver"), f("history_met")))
    rule("sequence_done", orL(notL(f("pending_sequence")), andL(f("override"), notL(f("goal_bound")))))
    rule("pending_request", orL(f("answer"), f("patterns")))
    rule("commit_step", andL(f("binding_valid"), f("derivation_active")))
    rule("continuation_root", andL(f("pending"), orL(f("needs_hand"), f("optional_target"))))
    rule("known_result", orL(f("decisive"), f("fully_known")))


def destination(action_value, object_value, default):
    """Project the unique available highest-specificity candidate."""
    options = (action_value, object_value, default)
    for index, value in enumerate(options):
        if holds("preferred_destination", available=value is not None,
                 more_specific=some(v is not None for v in options[:index])):
            return value
    return None


def ready(subject, held, required):
    valid = holds("binding_ready", requires_subject=required, occupied=held is not None,
                  bound=subject is not None)
    return holds("commit_step", binding_valid=valid, derivation_active=True)


def history_complete(count, minimum, required, seen):
    from collections import Counter
    from .interval_lcs import occurrences_met
    enough = every(occurrences_met(seen, skill, n) for skill, n in Counter(required or ()).items())
    return holds("history_complete", length_met=count >= (minimum or 0), all_seen=enough)


def known_milestones(milestones, completed):
    """Finite transitive closure over declared edges, then check supplied progress."""
    nodes = tuple(x[0] for x in milestones)
    paths = {(x[0], parent) for x in milestones for parent in x[4]}
    for via in nodes:
        incoming = [a for a, b in paths if b == via]
        outgoing = [b for a, b in paths if a == via]
        paths.update((a, b) for a in incoming for b in outgoing
                     if holds("path", direct=(a, b) in paths, first_leg=(a, via) in paths,
                              second_leg=(via, b) in paths))
    if not every(holds("cycle_free", reachable=(n, n) in paths, same=True) for n in nodes):
        raise ValueError("cyclic milestone requirements")
    if not every(holds("predecessors", matched=name in completed,
                       parents_done=every(parent in completed for parent in parents))
                 for name, _, _, _, parents, _ in milestones):
        raise ValueError("completed milestone is missing its declared predecessor progress")


def visual_needs_hand(skill, targeted=False):
    return holds("needs_hand", placement=skill in ("place", "insert", "pour"),
                 release_action=False, carry=skill == "lift", push=skill == "push",
                 targeted=targeted)


def occurrence(matches, complete=True):
    from .obligations import enabled
    complete = holds("covered", supplied=complete, scope_active=enabled("scope"),
                     occurrence_active=enabled("occurs"), identity_active=every((enabled("action_identity"), enabled("event_identity"))))
    observed = some(holds("occurs", in_scope=active, matches=match) for active, match in matches)
    return observed, holds("absent", complete=complete, occurred=observed)


def atom_evidence(positive, negative, closed_world=False):
    facts = dict(positive=positive, negative=negative, closed_world=closed_world)
    if not holds("known_atom", **facts):
        return None
    if positive:
        return True
    return False if holds("negative_atom", **facts) else None
