"""Reviewing an outside registry before a filler is allowed to speak for it."""

from pathlib import Path

import pytest

from domiknows.guard import Repository

from .asset_ontology import AssetOntology
from .kind_repository import RegisteredEntityKinds, SupplementedKinds, review

HERE = Path(__file__).parent


def ontology():
    loaded, _ = AssetOntology.load(HERE / "vlabench_asset_kinds.json")
    return loaded


class Answers(Repository):
    name = "stand-in registry"
    source = "stand-in registry"

    def __init__(self, kinds):
        self.kinds = dict(kinds)

    def lookup(self, *identifiers):
        return next((self.kinds[name] for name in identifiers if name in self.kinds), None)


def test_a_weaker_placement_is_consistent_and_a_sideways_one_is_not():
    """A benchmark hierarchy is coarser than this taxonomy, which is agreement, not conflict."""
    declared = ontology()
    report = review(Answers({"ChemistryTube": "portable", "Plate": "labware"}), declared,
                    ["ChemistryTube", "Plate", "Nowhere"])
    # `labware` descends from `portable`, so a registry calling a tube portable agrees.
    assert report["weaker"] == [("ChemistryTube", "labware", "portable")]
    # `labware` is not an ancestor of `flat_dish`; calling a plate labware is a real conflict.
    assert report["conflict"] == [("Plate", "flat_dish", "labware")]
    assert report["unplaced"] == [("Nowhere", None)]


def test_an_asset_the_table_does_not_name_is_reported_as_newly_placed():
    report = review(Answers({"Whatsit": "solid_item"}), ontology(), ["Whatsit"])
    assert report["placed"] == [("Whatsit", "solid_item")]
    assert not report["conflict"]


def test_the_registry_walks_its_own_ancestry_to_a_declared_kind():
    class Base: pass
    class Middle(Base): pass
    class Leaf(Middle): pass

    repository = RegisteredEntityKinds({"Base": "portable"}, {"Leaf": Leaf, "Middle": Middle})
    assert repository.ancestry("Leaf") == ("Middle", "Base")
    assert repository.lookup("leaf_1", "Leaf") == "portable"
    # What the registry does not hold, it does not answer for.
    assert repository.lookup("other_1", "Absent") is None
    assert repository.resolved == {"Leaf": ("Base", "portable")}


def test_a_class_whose_ancestry_names_no_declared_kind_is_left_alone():
    """`CommonContainer` subsumes a fridge and a vase, so it carries no kind and answers none."""
    class Entity: pass
    class CommonContainer(Entity): pass
    class Fridge(CommonContainer): pass

    repository = RegisteredEntityKinds({"Table": "surface"}, {"Fridge": Fridge})
    assert repository.lookup("fridge_1", "Fridge") is None


@pytest.mark.skipif(__import__("importlib.util", fromlist=["util"]).find_spec("VLABench") is None,
                    reason="the VLABench registry is only installed with the simulator")
def test_the_real_registry_never_contradicts_the_declared_kinds():
    declared = ontology()
    repository = RegisteredEntityKinds(declared.members)
    report = review(repository, declared, sorted(repository.entities))
    assert report["conflict"] == []
    assert report["placed"], "the registry should place classes the table does not name"


def test_the_filler_reaches_the_rows_an_audit_reads_and_says_whose_word_they_are():
    """A scene's invariant rows are built before any plan is scored, so the filler acts there."""
    supplemented = SupplementedKinds(ontology(), Answers({"Snack": "portable"}))
    entities = {"plate_1": "Plate", "snack_1": "Snack", "mystery_1": "Unregistered"}
    declared = ontology().scene_rows(entities)
    rows = supplemented.scene_rows(entities)

    assert supplemented.placed == {"snack_1": ("Snack", "portable")}
    assert supplemented.unplaced == [("mystery_1", "Unregistered")]
    added = [row for row in rows["static_action_affordances"]
             if row not in declared["static_action_affordances"]]
    # `portable` states only that such a thing can be grasped, so only grasp rows appear.
    assert {row["skill"] for row in added} == {"grab", "left_grasp", "pick", "right_grasp"}
    assert {row["target"] for row in added} == {"snack_1"}
    # Every added row names the repository, never the declared table.
    assert {row["source"] for row in added} == {"stand-in registry"}
    # What the ontology already settled is untouched, under its own provenance.
    assert all(row in rows["static_action_affordances"]
               for row in declared["static_action_affordances"])
    assert {row["source"] for row in declared["static_action_affordances"]} == {ontology().source}


def test_a_scene_the_table_fully_covers_gains_nothing_and_asks_nothing():
    class Never(Repository):
        name = "unused"
        source = "unused"

        def __init__(self):
            self.asked = []

        def lookup(self, *identifiers):
            self.asked.append(identifiers)
            return None

    repository = Never()
    supplemented = SupplementedKinds(ontology(), repository)
    entities = {"plate_1": "Plate"}
    assert supplemented.scene_rows(entities) == ontology().scene_rows(entities)
    assert repository.asked == [] and supplemented.placed == {}
