"""Observed-only bindings for the shared signed transition program.

These extensions run after the abstract action effects. Transfers bind the
contents of the held vessel and use the pre-action facts as their base.
"""
from domiknows.embodiedAgent.effects import effects
from domiknows.embodiedAgent.transitions import update_facts

SCHEMA = (("observed_consequences", (
    (("transfer", "bound"), ("moved", "!old_contents")),
    (("find", "entity"), ("located",)),
    (("grasp", "subject"), ("!old_contacts",)),
    (("supported", "bound", "floor"), ("floor",)),
    (("supported", "bound", "!floor"), ("support",)),
    (("symmetric", "subject"), ("reverse_nextto",)),
    (("behavior", "ontop"), ("!contact",)),
    (("toggle", "dishwasher"), ("!dirt",)),
    (("slice", "entity"), ("parts",)),
)),)


def observed_effects(name, args, subject, destination, relation, before, predicted, *, grasp, behavior):
    entity = args[0] if args else None
    observations = dict(
        transfer="transfer_contents" in name, bound=subject is not None and destination is not None,
        find=name == "find", entity=entity is not None, grasp=grasp, subject=subject is not None,
        supported=relation in ("nextto", "under"), floor=bool(destination and destination.startswith("room_floor_")),
        symmetric=relation == "nextto" or name.endswith("_nextto_ontop"),
        behavior=bool(behavior), ontop=relation == "ontop", toggle=name == "toggle_on",
        dishwasher=bool(entity and entity.startswith("dishwasher_")), slice=name == "slice")
    contents = {f for f in before if len(f) == 3 and f[0] == "inside" and f[2] == subject}
    moved = {("inside", f[1], destination) for f in contents}
    bindings = dict(
        moved=moved, old_contents=contents - moved,
        located={("nextto", "character", entity)},
        old_contacts={f for f in predicted if f[0] in {"nextto", "touching", "under", "onfloor"} and subject in f[1:]},
        floor={("onfloor", subject, destination)},
        support={(f[0], subject, f[2]) for f in before if len(f) == 3
                 and f[1] == destination and f[0] in {"inside", "ontop", "onfloor"}},
        reverse_nextto={("nextto", entity, subject)}, contact={("touching", subject, destination)},
        dirt={f for f in before if len(f) >= 2 and f[0] in {"dusty", "stained"}
              and ("inside", f[1], entity) in before},
        parts={(f[0], entity + suffix, *f[2:]) for f in predicted if entity and len(f) >= 2 and f[1] == entity
               for suffix in ("_part_0", "_part_1")})
    yes, no = effects("observed_eai_transition", SCHEMA, observations, bindings)
    return update_facts(predicted, set(), yes, no)[0]

# A repeated release may already be satisfied while a different object is
# held. Only a matching source may be removed from that hand.
RELEASE = (("release_binding", (
    (("placement", "!transfer"), ("clear_hand",)),
    (("pour", "water"), ("clear_hand",)),
    (("release", "matching_source"), ("clear_hand",)),
)),)


def releases_hand(name, relation, subject, held):
    from domiknows.embodiedAgent.sources import matches_source
    observations = dict(placement=relation is not None, transfer="transfer_contents" in name,
                        pour=name == "pour", water=bool(subject and subject.rsplit("_", 1)[0] == "water"),
                        release=name in {"drop", "putobjback", "left_release", "right_release", "right_realease"},
                        matching_source=matches_source(held, subject))
    yes, _ = effects("eai_release_binding", RELEASE, observations, {"clear_hand": ("clear",)})
    return "clear" in yes


RECEIPTS = (("placement_receipts", (
    (("grasp",), ("!same_hand", "!same_object")),
    (("release", "held"), ("!same_hand",)),
    (("release", "held", "placement", "empty_after"), ("receipt",)),
)),)


def placement_receipts(previous, before, after, operation, args):
    """Keep provenance separately from physical facts and benchmark goals."""
    hand, obj = operation.hand, operation.subject
    key = (hand, operation.action, tuple(args))
    receipt = (key, obj)
    observations = dict(grasp=operation.grasp, release=operation.release,
                        held=obj is not None and dict(before.holdings).get(hand) == obj,
                        placement=operation.relation is not None,
                        empty_after=dict(after.holdings).get(hand) is None)
    bindings = dict(same_hand={r for r in previous if r[0][0] == hand and r != receipt},
                    same_object={r for r in previous if r[1] == obj},
                    receipt={receipt})
    add, remove = effects("eai_placement_receipts", RECEIPTS, observations, bindings)
    return update_facts(previous, set(), add, remove)[0]
