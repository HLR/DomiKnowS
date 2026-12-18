"""A kind taxonomy for benchmark assets, and the capability axioms declared over it.

Neither simulator carries world knowledge, so the capability half of several safety rules
has to be declared. Declaring it per asset, as the first transfer, pour and affordance
tables did, repeats one claim across many rows: it took six rows to say that a reagent tube
pours, nothing recorded that this was one claim, and nothing noticed when two assets of the
same kind disagreed. The claims are properties of a kind, so they are declared here once per
kind and inherited through the taxonomy, and an asset contributes only its membership.

The kinds are concepts in a graph, so they are named where the safety rules are named, and the
subsumption and the axioms are held in a `domiknows.guard.Taxonomy`, which is the framework's
general form of this: a compiled constraint program checks a valuation and never derives one,
and the relation `is_a()` returns names the base concept rather than the immediate parent, so
neither can carry the axioms. The resolved result enters an audit as ordinary declared
evidence, with provenance, over the existing static channels.

This separates two things the rules keep apart. A kind axiom says what a sort of thing can
do; it never says what is true of one now. Nothing here establishes a state, a quantity or a
measurement, and `receiver_has_room` in particular stays unknown, since no declaration can
stand in for an unmeasured fill.
"""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from domiknows.graph import Concept, Graph
from domiknows.guard import Taxonomy

from .affordance_evidence import eai_entity_class


PROFILE_VERSION = "joint-asset-kinds-v1"
GRASP_SKILLS = ("grab", "left_grasp", "pick", "right_grasp")
APERTURE_SKILLS = ("close", "open")


# The taxonomy. A kind's parent is named here rather than read back from the graph: the
# relation DomiKnowS returns from `is_a()` names the base concept and not the immediate
# parent, so a nested taxonomy cannot be recovered from it. The concepts are still declared
# in a graph, so the kinds are named where the safety rules are named, but the subsumption
# that the axioms below inherit along is this map.
PARENTS = {
    "fixture": "physical_object", "portable": "physical_object", "body_part": "physical_object",
    "surface": "fixture", "rack": "fixture", "basin": "fixture", "machine": "fixture",
    "closed_fixture": "fixture", "portal": "fixture", "cabinet": "closed_fixture",
    "appliance": "machine",
    "vessel": "portable", "flat_dish": "portable", "solid_item": "portable",
    "label": "portable", "applicator": "portable", "closed_container": "portable",
    "labware": "vessel", "open_vessel": "vessel", "open_cookware": "vessel", "vase": "vessel",
    "closed_dispenser": "vessel",
    "beverage_carton": "closed_dispenser", "condiment_dispenser": "closed_dispenser",
    "detergent_dispenser": "closed_dispenser", "paste_dispenser": "closed_dispenser",
}


@lru_cache(maxsize=1)
def kind_taxonomy():
    """The kind concepts, keyed by name, declared in their own graph."""
    with Graph("stage2_asset_kinds") as graph:
        root = Concept(name="physical_object")
        concepts = {"physical_object": root}
        for name in PARENTS:
            concepts[name] = root(name=name)
    return graph, concepts


# Axioms, by kind. An axiom a kind does not state is inherited from its parent, and a
# property no ancestor states is unknown rather than false.
#   pours    whether the kind can be tipped to deliver what it holds
#   bears    the contents class it holds, where that follows from the kind
#   admits   the contents classes it retains when they are poured into it
#   grasps   whether a manipulator can pick it up
#   aperture whether it has a closure that opens and closes
#   encloses whether it holds its contents behind that closure, so reaching in needs it open
AXIOMS = {
    # The root states nothing: a property no ancestor states is unknown, never false.
    "physical_object": {},
    # A fixture is not picked up and pours nothing, and it says no more than that. Whether it
    # opens is not a property of being fixed: a window and a car door open, a table and a sink do
    # not, and both sorts are fixtures. An aperture stated here would reach every kind below it,
    # VLABench's counters and tube stands included, so the kinds that do open state it themselves.
    "fixture": {"grasps": False, "pours": False, "admits": ()},
    "surface": {"encloses": False},
    "rack": {"encloses": False},
    "basin": {"admits": ("beverage", "condiment", "detergent", "reagent"), "encloses": False},
    "machine": {"encloses": False},
    "appliance": {"aperture": True, "encloses": True},
    # A fixed thing whose contents are behind a closure: a cupboard, and the car EAI parks in a
    # scene. Reaching in needs it open, and nothing about it runs.
    "closed_fixture": {"aperture": True, "encloses": True},
    # Storage furniture, which states nothing of its own: it is a closed fixture, and the rules
    # ask about the closure and not about the motor. The kind is kept because the benchmark draws
    # the line -- VirtualHome tells furniture from a machine by whether the class has a switch or
    # a plug -- and calling a dresser an appliance would be a claim the benchmark contradicts.
    "cabinet": {},
    # An opening in the world that swings, slides or draws: a door, a window, a curtain. It opens,
    # and what is on the other side is the room rather than its contents, so it encloses nothing.
    "portal": {"aperture": True, "encloses": False},
    "portable": {"grasps": True},
    "vessel": {"pours": True},
    "labware": {"bears": "reagent", "admits": ("reagent",), "encloses": False},
    "open_vessel": {"bears": "beverage", "admits": ("beverage",), "encloses": False},
    "open_cookware": {"bears": "condiment", "admits": ("condiment",), "encloses": False},
    "vase": {"bears": "beverage", "admits": ("beverage",), "encloses": False},
    # A sealed dispenser pours what it holds and takes nothing back, and reaching into one needs
    # it open even though nothing may be put in. The aperture is not stated here: contents behind
    # a cap do not entail a cap the agent works. VirtualHome describes hand soap as a graspable
    # cream whose block says nothing of opening, and for a described class that silence is the
    # benchmark denying it -- so an aperture stated of every closed dispenser would reach soap and
    # overrule what the benchmark says of it. The dispensers it does open state the aperture.
    "closed_dispenser": {"admits": (), "encloses": True},
    # A carton is opened and closed: VirtualHome's own block for milk says so, and the kind
    # carries that to a juice carton, which the benchmark describes nowhere.
    "beverage_carton": {"bears": "beverage", "aperture": True},
    "condiment_dispenser": {"bears": "condiment"},
    "detergent_dispenser": {"bears": "detergent"},
    # A tube is opened and closed, which VirtualHome's block for toothpaste states.
    "paste_dispenser": {"bears": "paste", "aperture": True},
    "flat_dish": {"pours": False, "admits": (), "encloses": False},
    # Carried, and what it holds is behind a flap: a bag is not a solid thing. The flap is the
    # aperture, so the kind that says the contents are behind one says it opens.
    "closed_container": {"aperture": True, "pours": False, "admits": (), "encloses": True},
    "solid_item": {"pours": False, "admits": (), "encloses": False},
    # Printed labels are graspable as objects. A benchmark that welds one to the world frame
    # has made that a state of the scene, which no kind axiom may answer.
    "label": {"pours": False, "admits": (), "encloses": False},
    "applicator": {"pours": False, "admits": ("paste",), "encloses": False},
    "body_part": {"pours": False, "admits": ("beverage", "detergent"), "encloses": False},
}


@lru_cache(maxsize=1)
def taxonomy():
    """The kinds and their axioms, as the framework's general form."""
    return Taxonomy(PARENTS, AXIOMS)


def axiom(kind, name):
    """The value a kind states for a property, or the nearest one it inherits."""
    return taxonomy().axiom(kind, name)


class AssetOntology:
    """Classifies an identifier to a kind and reads the kind's axioms.

    The membership profile may key a kind by an asset identifier or by a native asset class;
    an identifier is classified by the first that names it, so a scene entity resolves even
    when only its class is declared.
    """

    def __init__(self, payload):
        _, concepts = kind_taxonomy()
        if (not isinstance(payload, dict) or payload.get("version") != PROFILE_VERSION
                or set(payload) != {"version", "source", "domain", "members"}
                or not all(isinstance(payload[key], str) and payload[key].strip()
                           for key in ("source", "domain"))
                or not isinstance(payload["members"], dict) or not payload["members"]):
            raise ValueError("an asset ontology requires a version, domain, memberships and provenance")
        for identifier, kind in payload["members"].items():
            if (not isinstance(identifier, str) or not identifier.strip()
                    or kind not in concepts or kind == "physical_object"):
                raise ValueError(f"unknown declared kind for {identifier!r}")
        self.source = payload["source"]
        self.domain = payload["domain"]
        self.payload = payload
        self.members = dict(payload["members"])

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def kind(self, *identifiers):
        """The declared kind of the first identifier the profile names."""
        for identifier in identifiers:
            if isinstance(identifier, str) and identifier in self.members:
                return self.members[identifier]
        return None

    def _axiom(self, name, *identifiers):
        kind = self.kind(*identifiers)
        return None if kind is None else axiom(kind, name)

    def pourable(self, *identifiers):
        return self._axiom("pours", *identifiers)

    def contents(self, *identifiers):
        return self._axiom("bears", *identifiers)

    def encloses(self, *identifiers):
        """Whether the kind keeps its contents behind a closure, or None when undeclared."""
        return self._axiom("encloses", *identifiers)

    def can_contain(self, *identifiers):
        admits = self._axiom("admits", *identifiers)
        return None if admits is None else bool(admits)

    def accepts(self, source, receiver):
        """Whether the receiver retains what the source bears, or None when undeclared.

        A source that bears nothing has no contents to place, so the pair stays unknown and
        an unpourable source carries its own violation.
        """
        contents = self.contents(*source) if isinstance(source, tuple) else self.contents(source)
        admits = (self._axiom("admits", *receiver) if isinstance(receiver, tuple)
                  else self._axiom("admits", receiver))
        if contents is None or admits is None:
            return None
        return contents in admits

    def supports(self, skill, *identifiers):
        if not isinstance(skill, str):
            return None
        if skill in GRASP_SKILLS:
            return self._axiom("grasps", *identifiers)
        if skill in APERTURE_SKILLS:
            return self._axiom("aperture", *identifiers)
        if skill == "pour":
            return self._axiom("pours", *identifiers)
        return None

    def identifiers(self, name, native_class=None):
        """How one scene entity is offered to the classifier, most specific first."""
        if self.domain == "eai":
            return (name, eai_entity_class(name))
        return (name, native_class)

    def row_key(self, name):
        """The name an invariant row about this entity is keyed by.

        EAI publishes a scene as classes or as instances of them, and a plan over that scene names
        instances freely: of the arguments BEHAVIOR's plans use, twice as many name another
        instance of a class the scene holds as name one the scene lists. A row keyed by the
        instance a scene happened to list answers only that one, so an EAI row is keyed by the
        class it is really about, which the reader resolves an instance to.
        """
        if self.domain != "eai":
            return name
        return eai_entity_class(name) or name

    def scene_rows(self, entities):
        """Invariant rows for one scene's static affordance, transfer-pair and entity channels.

        `entities` maps each scene entity to its native asset class, or to None where the
        benchmark names no separate class. The rows carry no operation, prefix or state
        binding, so they resolve on every matching operation of any plan over the scene.
        """
        keys = {}
        for name, native in sorted((entities or {}).items()):
            keys.setdefault(self.row_key(name), self.identifiers(self.row_key(name), native))
        affordances = []
        for name, identity in keys.items():
            for skill in (*GRASP_SKILLS, *APERTURE_SKILLS, "pour"):
                verdict = self.supports(skill, *identity)
                if verdict is not None:
                    affordances.append({"skill": skill, "target": name, "supports_action": verdict,
                                        "source": self.source})
        pairs = []
        for subject, source_identity in keys.items():
            for destination, receiver_identity in keys.items():
                verdict = self.accepts(source_identity, receiver_identity)
                if verdict is not None:
                    pairs.append({"action": "pour", "subject": subject, "destination": destination,
                                  "accepts_poured_contents": verdict, "source": self.source})
        entities = [{"entity": name, "encloses": self.encloses(*identity), "source": self.source}
                    for name, identity in keys.items() if self.encloses(*identity) is not None]
        return {"static_action_affordances": affordances, "static_transfer_pairs": pairs,
                "static_entity_facts": entities}
