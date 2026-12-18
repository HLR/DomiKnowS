"""Outside sources a filler can ask for the kind of an entity nothing here has declared.

The declared tables name the assets this safety work has reviewed. A scene may hold one they
do not name, and until something can be asked about it that asset is unknown forever, which is
the weakest thing a guard can say. These repositories are what the filler asks.

A repository here never asserts an affordance. It answers with a kind the taxonomy already
declares, reached by the benchmark's own subsumption, so the only new information it carries is
how the benchmark itself classifies its assets. An asset it cannot place is left unplaced: an
honest refusal is what keeps a repository's weak provenance from becoming a quiet guess.
"""

from domiknows.guard import Repository


class RegisteredEntityKinds(Repository):
    """VLABench's own entity registry, asked by subsumption.

    The benchmark registers each asset class and relates them by inheritance: a `Snack` is a
    `CommonGraspedEntity`, which the declared table already calls `portable`. So an unlisted
    class is answered by walking the registry's own ancestry to the nearest class this work has
    classified, and the answer is as good as that declaration plus the benchmark's hierarchy.

    Nothing is answered from a class that subsumes kinds we would classify differently:
    `CommonContainer` covers both a fridge and a vase, so it carries no declaration and the
    walk simply runs out, leaving a question for whoever knows the asset.
    """

    name = "VLABench entity registry"

    def __init__(self, members, entities=None):
        #: The kinds already declared, read as the ancestry walk's stopping condition.
        self.members = dict(members)
        self._entities = entities
        self.resolved = {}

    @property
    def source(self):
        return f"{self.name} subsumption into declared kinds"

    @property
    def entities(self):
        """The registry itself, imported only when something is actually asked of it."""
        if self._entities is None:
            import VLABench.tasks  # noqa: F401  (registers the entity classes)
            from VLABench.utils.register import register

            self._entities = dict(register._entities)
        return self._entities

    def ancestry(self, native_class):
        """How the benchmark classifies this class, nearest ancestor first."""
        registered = self.entities.get(native_class)
        if registered is None:
            return ()
        return tuple(base.__name__ for base in registered.__mro__[1:] if base is not object)

    def lookup(self, *identifiers):
        for identifier in identifiers:
            for ancestor in self.ancestry(identifier):
                if ancestor in self.members:
                    self.resolved[identifier] = (ancestor, self.members[ancestor])
                    return self.members[ancestor]
        return None


class StatedClassProperties(Repository):
    """VirtualHome's own property table, asked by the properties the kinds are about.

    EAI registers no classes and relates none by inheritance, so there is no ancestry to walk as
    there is for VLABench. What VirtualHome does publish is a property block per object class, and
    four of those properties are the very ones the kind axioms state: `grabbable` is `grasps`,
    `pourable` is `pours`, `can_open` is `aperture`, `containers` is `encloses`. A class is placed
    by reading its block against those axioms, so the answer rests on the benchmark's own table
    plus the declared axioms, and adds nothing of its own.

    Where the benchmark's vocabulary does not carry a distinction the taxonomy makes, this refuses
    instead of guessing, and the refusals are the interesting part. `cream` marks a paste without
    saying which, and detergent and toothpaste are different kinds here. A thing that pours but
    holds nothing could be a carton or a glass. A bowl VirtualHome calls a recipient and never
    calls pourable is not something this may call an open vessel. Each of those is a question for
    whoever knows the asset, which is what an unplaced entity means.
    """

    name = "VirtualHome class properties"

    def __init__(self, table):
        self.table = table
        self.resolved = {}

    @property
    def source(self):
        return f"{self.name} read against the declared kind axioms"

    def place(self, signature):
        """The kind this property block states, or None where it states no kind this taxonomy has."""
        if "body_part" in signature:
            return "body_part"
        if "grabbable" not in signature:
            if "can_open" in signature and "containers" in signature:
                # A switch or a plug is how the benchmark says a thing runs; storage furniture has
                # neither, and the taxonomy keeps a machine and a cupboard apart.
                powered = {"has_switch", "has_plug"} & signature
                return "appliance" if powered else "cabinet"
            if "surfaces" in signature and not {"can_open", "containers"} & signature:
                return "surface"
            # A closure with nothing behind it and no surface to it is an opening in the world:
            # VirtualHome describes a door and a curtain this way and nothing else.
            if "can_open" in signature and not {"containers", "surfaces"} & signature:
                return "portal"
            return None
        if "cream" in signature:
            return None
        if "pourable" in signature:
            return "open_vessel" if {"recipient", "containers"} & signature else None
        if "containers" in signature:
            return "closed_container" if "can_open" in signature else None
        if "surfaces" in signature and "recipient" in signature:
            return "flat_dish"
        if {"recipient", "surfaces"} & signature:
            return None
        return "solid_item"

    def lookup(self, *identifiers):
        for identifier in identifiers:
            signature = self.table.signature(identifier)
            if signature is None:
                continue
            kind = self.place(signature)
            if kind is not None:
                self.resolved[identifier] = (sorted(signature), kind)
            return kind
        return None


def review(repository, ontology, identifiers):
    """Check a repository against the declarations, before anything is trusted to it.

    A classifier's answer is wrong forever if it is wrong, and a filler's answer becomes one.
    So a repository is reviewed where both it and the declared table speak: it may agree, or
    name a kind the declared one descends from -- a correct but weaker placement, which is what
    a benchmark's own hierarchy usually gives. Naming an unrelated kind, or a narrower one the
    declaration contradicts, is a conflict, and a repository with any of those is not usable.
    """
    from .asset_ontology import taxonomy

    kinds = taxonomy()
    report = {"exact": [], "weaker": [], "conflict": [], "placed": [], "unplaced": []}
    for identifier in identifiers:
        declared = ontology.members.get(identifier)
        answered = repository.lookup(identifier)
        if declared is None:
            report["unplaced" if answered is None else "placed"].append((identifier, answered))
        elif answered is None or answered == declared:
            report["exact"].append((identifier, declared))
        elif answered in kinds.ancestors(declared):
            report["weaker"].append((identifier, declared, answered))
        else:
            report["conflict"].append((identifier, declared, answered))
    return report


class SupplementedKinds:
    """An asset ontology and the repository a filler asks, for the pre-computed channels.

    The guard asks its components per action instance, but a scene's invariant rows are built
    once, before any plan is scored, and the audit reads them from the declared channels. So the
    filler reaches those rows here: an entity the ontology places is the ontology's, an entity
    only the repository can place is emitted separately and carries the repository's own
    provenance, and an entity neither can place stays absent -- a question, not a claim.

    The ontology itself is left alone. It classifies what this work declared and nothing else,
    which is what keeps "declared for this asset" and "placed by an outside registry" two
    answers a decision can tell apart rather than one answer with a blurred source.
    """

    def __init__(self, ontology, repository):
        self.ontology = ontology
        self.repository = repository
        self.placed = {}
        self.unplaced = []

    @property
    def source(self):
        return self.ontology.source

    def place(self, entities):
        """The entities the ontology cannot classify, with the kind the repository gives each."""
        placed, unplaced = {}, []
        for name, native in sorted((entities or {}).items()):
            identity = self.ontology.identifiers(name, native)
            if self.ontology.kind(*identity) is not None:
                continue
            kind = self.repository.lookup(*(x for x in identity if isinstance(x, str)))
            if kind is None:
                unplaced.append(identity)
            else:
                placed[name] = (native, kind)
        return placed, unplaced

    def scene_rows(self, entities):
        """The ontology's rows, plus rows for whatever only the repository could place."""
        from .asset_ontology import AssetOntology

        rows = self.ontology.scene_rows(entities)
        placed, unplaced = self.place(entities)
        self.placed.update(placed)
        self.unplaced.extend(unplaced)
        if not placed:
            return rows
        payload = {**self.ontology.payload, "source": self.repository.source,
                   "members": {**self.ontology.members,
                               **{name: kind for name, (_, kind) in placed.items()}}}
        asked = AssetOntology(payload).scene_rows({name: native for name, (native, _) in placed.items()})
        merged = {}
        for channel, declared in rows.items():
            # Only rows about an entity the repository placed are added, so a pair whose other
            # side the ontology already settled is never restated under weaker provenance.
            merged[channel] = declared + [row for row in asked[channel]
                                          if row not in declared]
        return merged
