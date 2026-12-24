"""Benchmark taxonomy integrations and compatibility exports for the shared guard."""
from pathlib import Path

from domiknows.guard import Classifier, Observation, TaxonomyClassifier, TaxonomyFiller
from domiknows.embodiedAgent.bindings import (
    MIXED, OBLIGATIONS, OWNERSHIP, PlanDescriptor, OwnedEvidence, SOURCES, STATUS,
    audit_coverage, coverage, decide, guard_for, obligations, rule_guard, safety_predicates,
    unowned, _ASKED_KINDS,
)
from .asset_ontology import AssetOntology, taxonomy
from .kind_repository import RegisteredEntityKinds, StatedClassProperties


# How a kind axiom answers each predicate a classifier owes, by the role whose entity it reads.
CLASSIFIER_QUESTIONS = {
    "source_pourable": ("pours", "source", None),
    "target_supports_action": ("skill", "target", None),
    "receiver_can_contain": ("admits", "destination", lambda admits: bool(admits)),
    "enclosed_receiver": ("encloses", "destination", None),
}


if set(_ASKED_KINDS) != set(CLASSIFIER_QUESTIONS):
    raise ValueError("a filler is named as an owner of a kind question no taxonomy reader asks")


def kind_questions(ontology):
    """The kind questions an action instance raises, as a taxonomy reader asks them.

    A classifier and a filler ask exactly the same questions; they differ only in where the
    answer comes from, so the questions are built once and given to both.
    """

    def question(predicate, axiom_name, role, derive):
        def ask(instance):
            entity = instance.descriptor.get(role)
            if entity is None:
                return ()
            identity = ontology.identifiers(entity, instance.descriptor.get(f"{role}_class"))
            if axiom_name == "skill":
                skill = instance.descriptor.get("skill") or instance.descriptor.get("action")
                axiom = ("grasps" if skill in ("pick", "grab", "left_grasp", "right_grasp")
                         else "aperture" if skill in ("open", "close")
                         else "pours" if skill == "pour" else None)
                return () if axiom is None else ((axiom, identity, predicate),)
            return ((axiom_name, identity, predicate) if derive is None
                    else (axiom_name, identity, predicate, derive),)
        return ask

    return {predicate: question(predicate, axiom_name, role, derive)
            for predicate, (axiom_name, role, derive) in CLASSIFIER_QUESTIONS.items()}


def asset_classifier(path, *, name=None):
    """A classifier for one benchmark, reading the kind axioms for the selected entities."""
    ontology, _ = AssetOntology.load(path)
    return TaxonomyClassifier(taxonomy(), ontology.members, kind_questions(ontology),
                              source=ontology.source, name=name or f"{ontology.domain} kinds")


def asset_filler(path, repository=None, *, name=None):
    """A filler that asks a repository about the assets the declared table does not name.

    The classifier and this filler answer the same four predicates, which is why those name two
    owners: a kind this work reviewed, or a kind an outside registry placed. The filler never
    speaks about an asset the table already names, so the declaration always wins and the
    repository is asked only what is actually missing.
    """
    ontology, _ = AssetOntology.load(path)
    if repository is None:
        repository = _repository_for(ontology, Path(path))
    return TaxonomyFiller(taxonomy(), repository, kind_questions(ontology),
                          declared=ontology.members,
                          name=name or f"{ontology.domain} unlisted assets")


def _repository_for(ontology, path):
    """The source this benchmark actually has to be asked.

    Each benchmark publishes its classification differently, and asking the wrong one is a filler
    that can never answer: VLABench registers its classes and relates them by inheritance, while
    EAI registers nothing and instead states a property block per class. One default asked the
    registry for both, so every unlisted EAI asset stayed unknown however many a scene held.
    """
    if ontology.domain == "eai":
        from .eai_class_properties import ClassProperties

        table, _ = ClassProperties.load(path.with_name("eai_class_properties.json"))
        return StatedClassProperties(table)
    return RegisteredEntityKinds(ontology.members)


class ContentsClassifier(Classifier):
    """A second classifier, for the one declared predicate that reads two kinds at once.

    Whether a receiver takes what a source holds is a relation between two kinds, not an
    axiom of either, so it is answered here rather than by reading one kind's axioms. The
    guard sees two classifiers, which is what the plural in the architecture is for.
    """

    provides = frozenset({"receiver_accepts_contents"})

    def __init__(self, ontology, name=None):
        super().__init__(name=name or f"{ontology.domain} contents")
        self.ontology = ontology

    def read(self, instance):
        source, destination = (instance.descriptor.get(role) for role in ("source", "destination"))
        if source is None or destination is None:
            return {}
        verdict = self.ontology.accepts(
            self.ontology.identifiers(source, instance.descriptor.get("source_class")),
            self.ontology.identifiers(destination, instance.descriptor.get("destination_class")))
        if verdict is None:
            return {}
        return {"receiver_accepts_contents": Observation(verdict, self.ontology.source)}


def pour_guard(path, *, admits=None):
    """A guard that decides what a pour's declared half allows, for one benchmark."""
    ontology, _ = AssetOntology.load(path)
    return guard_for("safety", (asset_classifier(path), ContentsClassifier(ontology),
                                PlanDescriptor()), admits=admits)
