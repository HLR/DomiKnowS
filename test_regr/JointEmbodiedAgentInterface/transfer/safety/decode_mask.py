"""The kind axioms as a decoder constraint, for the half of the catalogue that can be one.

A rule can act on the decoder only where its facts are settled before the token is chosen. That
is true of a kind axiom and of nothing else here: whether an asset class can be grasped, and
whether it retains what is put into it, are properties of the class, read off the entity table
with no simulator and no prefix. Everything a state monitor owes -- a clearance, a fill, a force
-- describes a state that exists only after the prefix has run, so it stays a post-plan audit.

The executor view already carries the mechanism. An action declares the capability its subject or
destination must have, and a supplied property decides it: declared false refutes the candidate,
and a property nobody declared stays absent, which the grounded check reports as missing rather
than as a refusal. That asymmetry is the whole safety argument for masking at all. A mask that
fired on an undetermined predicate would refuse correct plans, which is the one failure a guard
must not have, so this module supplies a property only where the axiom decides it.
"""

from pathlib import Path

from ...generalization.executor_policy import DESTINATION, SUBJECT, Action, ExecutorProfile
from .asset_ontology import AssetOntology


KIND_PROFILE = Path(__file__).with_name("vlabench_asset_kinds.json")


#: The capability each action asks of the entity it acts on, and the axiom that answers it.
GRASPABLE = "graspable"
RETAINS = "retains"

#: What a pick does to the hand, and what an insert gives back. The grounded view tracks holdings
#: from the action declarations, but its capacity test reads a second grasp of the *same* object as
#: a harmless re-grasp, which the catalogue's `capacity` rule refuses: a pick with a full hand needs
#: `regrasp_allowed`, and this adapter does not allow it. So the hand is also carried as a fact the
#: pick consumes and the insert restores, which is the audit's own bookkeeping -- it releases on
#: insert and holds through a pour -- and the two can then no longer disagree about the same plan.
HAND_EFFECTS = (("pick", (), (("hand_empty", "$hand"),), ()),
                ("insert", (("hand_empty", "$hand"),), (), ()))


def _actions(capabilities):
    return (Action("pick", (SUBJECT,), grasp=True, requires_empty=True,
                   affordances=((SUBJECT, GRASPABLE),) if capabilities else ()),
            Action("insert", (DESTINATION,), requires_held=True, release=True,
                   affordances=((DESTINATION, RETAINS),) if capabilities else ()),
            Action("pour", (DESTINATION,), requires_held=True,
                   affordances=((DESTINATION, RETAINS),) if capabilities else ()))


#: The frozen source actions, each declaring what it needs of its target. The actions, hands and
#: capacities are the executor's own; only the capability requirements and the hand bookkeeping are
#: added here, so a plan this profile admits is one the frozen executor would also accept.
GUARDED_PROFILE = ExecutorProfile(_actions(True), capacities=(("right", 1),),
                                  initial_holdings=(("right", None),), effects=HAND_EFFECTS)

#: The same actions with no capability declared, for the arm that isolates the mask: it decodes
#: under the same grounded view -- holdings, capacity, the hand fact, the executor's own operation
#: binding -- and differs from the guarded arm only in whether the kind axioms are supplied.
PLAIN_PROFILE = ExecutorProfile(_actions(False), capacities=(("right", 1),),
                                initial_holdings=(("right", None),), effects=HAND_EFFECTS)


def ontology(path=KIND_PROFILE):
    return AssetOntology.load(path)


def scene_properties(entities, declared):
    """What the kinds decide about each entity of one scene, and nothing else.

    `entities` is the scene's own table, in pointer order. An entity whose kind the table does not
    name, or whose kind states no verdict for the question, contributes no property at all: the
    decoder then treats that candidate as undetermined and leaves it alone.
    """
    rows = []
    for index, name in enumerate(entities):
        identity = declared.identifiers(declared.row_key(name))
        for prop, verdict in ((GRASPABLE, declared.supports("pick", *identity)),
                              (RETAINS, declared.can_contain(*identity))):
            if verdict is not None:
                rows.append((index, prop, bool(verdict)))
    return tuple(rows)


def mask_bindings(declared):
    """A decoder binding of the kind axioms, to be added to the usual scene observations."""
    def bindings(row, public):
        return {"executor_properties": scene_properties(public["entities"], declared)}

    return bindings


def refused_candidates(entities, declared):
    """Which pointers each guarded action can no longer name, for the receipt.

    A mask is only as honest as the list of what it removes, so a run records this beside its
    results rather than leaving the reader to infer it from a violation count that fell.
    """
    properties = {(index, prop): truth for index, prop, truth in scene_properties(entities, declared)}
    refused = {}
    for action in GUARDED_PROFILE.actions:
        for _, capability in action.affordances:
            blocked = [index for index, name in enumerate(entities)
                       if properties.get((index, capability)) is False]
            if blocked:
                refused[action.name] = blocked
    return refused
