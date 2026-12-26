"""Visual action bindings for the shared DomiKnowS signed-effect executor."""
from domiknows.embodiedAgent.effects import effects


SPATIAL = (
    (("pick", "subject"), ("clear",)),
    (("place", "subject", "destination"), ("at", "clear")),
    (("place", "subject", "destination", "enclosed"), ("inside",)),
    (("insert", "subject", "destination"), ("inside", "clear")),
    (("pour", "subject", "destination"), ("poured_into",)),
    (("push", "subject", "destination"), ("pushed_to",)),
)
DOORS = (
    (("open_door", "entity"), ("open", "!closed")),
    (("close_door", "entity"), ("closed", "!open")),
)
SCHEMA = (("spatial_effects", SPATIAL), ("door_effects", DOORS))
SKILLS = tuple(dict.fromkeys(row[0][0] for _, rows in SCHEMA for row in rows))


def visual_effects(skill, entity, subject, destination, enclosed, doors):
    observations = {name: skill == name for name in SKILLS}
    observations.update(entity=entity is not None, subject=subject is not None,
                        destination=destination is not None, enclosed=bool(enclosed))
    bindings = {r: ((r, subject, destination),) for r in ("at", "inside", "poured_into", "pushed_to")}
    bindings.update({r: tuple((r, door) for door in doors) for r in ("open", "closed")})
    bindings["clear"] = tuple((r, subject) for r in ("at", "inside", "ontop", "inserted"))
    yes, no = effects("visual_transition", SCHEMA, observations, bindings)
    # Location invalidations are prefixes, not unary observations.
    return list(yes.difference(bindings["clear"])), list(no), list(yes.intersection(bindings["clear"]))
