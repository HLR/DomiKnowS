"""Execution semantics. Adapters ground observations, rules infer obligations."""
from domiknows.graph.logicalConstrain import andL, orL, notL, ifL
from .obligations import every, some, holds


def declare_execution(rule, f):
    rule("eligible_entity", orL(f("listed"), andL(f("instance"), f("indexed"))))
    rule("part_exists", andL(f("parent_known"), f("decomposed"), f("part_known")))
    rule("part_property", orL(andL(f("aggregate"), f("both_parts")),
                              andL(notL(f("aggregate")), f("direct"))))
    rule("capability", orL(andL(f("grasp"), f("graspable")),
                            andL(f("opening"), f("openable")),
                            andL(f("closing"), f("closeable")),
                            andL(f("pour"), f("pourable"))))
    rule("needs_hand", orL(f("placement"), f("release_action"), f("carry"),
                           andL(f("push"), f("targeted"))))
    rule("needs_container", orL(f("inside"), andL(f("visual"), f("pour"))))
    rule("needs_open", orL(f("inside_required"), andL(f("placement"), f("enclosed"))))
    rule("hand_consistent", notL(orL(andL(f("assigned"), f("denied")),
                                     andL(f("known"), f("observed"), notL(f("same"))))), permission=True)
    rule("exclude_holder", andL(f("known"), notL(f("same"))))
    rule("invalidate_location", andL(f("owner"), orL(f("grasp"), andL(f("places"), f("changed")))))
    rule("propagate", andL(f("linked"), f("relation_allowed"), f("bound")))
    rule("expanded_step", andL(f("schema"), f("pointer"), notL(orL(
        andL(f("check_distinct"), f("self_transfer")), f("fixture"), f("repeated"),
        f("wrong_target"), f("inaccessible")))), permission=True)
    rule("expansion_agrees", ifL(f("declared"), andL(f("known"), f("same"))), permission=True)
    rule("historical_position", andL(ifL(f("specified"), f("sequence_match")),
                                    ifL(f("cyclic"), f("cycle_match"))), permission=True)
    rule("outstanding", orL(f("grasp"), andL(f("prior"), notL(f("release")))))
    rule("owns_role", andL(f("active_hand"), f("occupied"), ifL(f("requested"), f("same"))))
    rule("ordered_witness", andL(f("present"), orL(f("first"), f("later"))))
    rule("witness_group", orL(andL(f("conjunction"), f("all_found")),
                               andL(notL(f("conjunction")), f("any_found"))))
    rule("criterion_proof", andL(f("criterion"), f("complete")))
    rule("role_match", orL(andL(f("explicit"), f("valid"), f("same")),
                            andL(notL(f("explicit")), f("held"), f("held_matches"))))
    rule("target_guard", ifL(andL(f("first"), f("requested")), f("matches")), permission=True)
    rule("execution_valid", andL(f("previous_valid"), f("step_valid")))
    rule("successful_plan", andL(f("execution"), f("goal")))


def eligible(listed, instance=False, indexed=False):
    return holds("eligible_entity", listed=listed, instance=instance, indexed=indexed)


def requirements(subject, *, grasp, opening, closing=False, pour, placement,
                 release_action=False, carry=False, push=False, targeted=False,
                 inside=False, visual=False, enclosed=False):
    properties = ("graspable", "openable", "closeable", "pourable")
    capabilities = tuple((subject, prop) for prop in properties
                         if holds("capability", grasp=grasp, opening=opening, closing=closing, pour=pour,
                                  **{name: name == prop for name in properties}))
    return dict(affordances=capabilities,
                requires_held=holds("needs_hand", placement=placement, release_action=release_action,
                                    carry=carry, push=push, targeted=targeted),
                container_required=holds("needs_container", inside=inside, visual=visual, pour=pour))


def hand_evidence(holdings, positive, negative, predicate, entities=()):
    """Merge each observed holding with the explicitly supplied hand slots."""
    explicit = dict(holdings)
    result = {}
    yes, no = set(positive), set(negative)
    for hand in sorted(set(explicit) | {"right", "left"}):
        observed = {fact[-1] for fact in positive
                    if len(fact) == 3 and fact == predicate(hand, fact[-1])}
        candidates = observed | ({explicit[hand]} if hand in explicit else set())
        for obj in candidates:
            atom = predicate(hand, obj)
            competitor = some(other != obj for other in candidates)
            if not holds("hand_consistent", known=True, assigned=obj is not None, denied=atom in no,
                         observed=competitor, same=False):
                raise ValueError("contradictory hand observations")
            # Ambiguous input has no winner even in diagnostic mode.
            if not holds("unique_owner", candidate=atom not in no, competitor=competitor):
                yes.discard(atom)
                continue
            result[hand] = obj
            if obj is not None:
                yes.add(atom)
            no.update(predicate(hand, other) for other in entities
                      if holds("exclude_holder", known=True, same=other == obj))
    return result, yes, no


def owns(holdings, hand, requested=None):
    return some(holds("owns_role", active_hand=h == hand, occupied=obj is not None,
                      requested=requested is not None, same=obj == requested) for h, obj in holdings)


def prefix_obligations(prefix, expected, cycle, holdings):
    outstanding = False
    for i, skill in enumerate(prefix):
        if not holds("historical_position", specified=expected is not None,
                     sequence_match=tuple((expected or ())[i:i+1]) == (skill,),
                     cyclic=bool(cycle), cycle_match=skill == (cycle or (None,))[i % (len(cycle) or 1)]):
            raise ValueError("completed_skill_prefix contradicts the task skill sequence or cycle")
        outstanding = holds("outstanding", prior=outstanding, grasp=skill == "pick",
                            release=skill in ("place", "insert"))
    if not holds("continuation", requires_hold=outstanding, held=owns(holdings, "right")):
        raise ValueError("completed grasp progress requires an explicitly held object")


def monitor_check(family, observations, missing=()):
    from domiknows.generation.grounded_facts import Check
    from .history import evidence
    observations = tuple(observations)
    missing = tuple(missing) + tuple(o.name for o in observations if o.truth is None)
    truth = evidence(tuple(o.truth for o in observations), missing)
    return Check(family, bool(observations), truth, missing, observations)


def target_match(explicit, valid, name, target, held):
    return holds("role_match", explicit=explicit, valid=valid, same=name == target,
                 held=held is not None, held_matches=held == target)


def execution_step(previous, checks, *, allowed=True):
    return holds("execution_valid", previous_valid=previous,
                 step_valid=every((allowed, *(c.satisfied is not False for c in checks))))
