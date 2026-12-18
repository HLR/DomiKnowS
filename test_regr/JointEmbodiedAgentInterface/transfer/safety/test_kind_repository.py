"""Reviewing an outside registry before a filler is allowed to speak for it."""

from pathlib import Path

import pytest

from domiknows.guard import Repository

from .asset_ontology import AssetOntology
from .eai_class_properties import ClassProperties, CLASS_PROPERTIES
from .kind_repository import (RegisteredEntityKinds, StatedClassProperties,
                              SupplementedKinds, review)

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


def properties(**blocks):
    """A stand-in class-property table, consistent by construction."""
    payload = {"version": "eai-class-properties-v1", "domain": "eai",
               "source": "stand-in survey", "properties": {k: sorted(v) for k, v in blocks.items()},
               "evidence": {"episodes": 1, "described_sightings": len(blocks),
                            "undescribed_sightings": 0,
                            "pairs": sum(len(v) for v in blocks.values()),
                            "pairs_stated_for_every_sighting": sum(len(v) for v in blocks.values())}}
    return ClassProperties(payload)


def test_a_class_property_table_refuses_a_property_the_benchmark_states_inconsistently():
    table = properties(mug=["grabbable"]).payload
    # A property stated of some instances of a class and withheld from others is not a statement
    # about the class, and nothing in the table could say which instances to believe.
    broken = {**table, "evidence": {**table["evidence"], "pairs_stated_for_every_sighting": 0}}
    with pytest.raises(ValueError, match="inconsistently"):
        ClassProperties(broken)
    with pytest.raises(ValueError, match="stated property"):
        ClassProperties({**table, "properties": {"mug": ["delicious"]}})


def test_the_virtualhome_properties_place_what_they_decide_and_refuse_the_rest():
    table = properties(
        microwave=["can_open", "containers", "has_switch"],   # a closure and something that runs
        dresser=["can_open", "containers"],                   # the same closure, nothing running
        table=["surfaces"],
        novel=["grabbable", "movable", "readable"],
        plate=["grabbable", "movable", "recipient", "surfaces"],
        hands_both=["body_part"],
        water=["drinkable", "pourable"],                      # pours, and is held by nothing
        bowl=["grabbable", "movable", "recipient"],           # a receiver the benchmark never pours
        soap=["cream", "grabbable", "movable"],               # a paste, and it does not say which
        sink=["containers", "recipient"],                     # contents, and no closure
        door=["can_open"],                                    # a closure, and nothing behind it
        curtain=["can_open", "cover_object", "movable"],
    )
    repository = StatedClassProperties(table)
    assert repository.lookup("microwave") == "appliance"
    assert repository.lookup("dresser") == "cabinet"
    assert repository.lookup("table") == "surface"
    assert repository.lookup("novel") == "solid_item"
    assert repository.lookup("plate") == "flat_dish"
    assert repository.lookup("hands_both") == "body_part"
    # A closure with no contents and no surface to it is an opening in the world, which the
    # taxonomy now holds: the two classes VirtualHome describes that way are a door and a curtain.
    assert repository.lookup("door") == "portal" and repository.lookup("curtain") == "portal"
    # Each refusal is a distinction VirtualHome's vocabulary does not carry, so it is a question
    # for whoever knows the asset rather than a kind this may choose.
    for unplaced in ("water", "bowl", "soap", "sink"):
        assert repository.lookup(unplaced) is None, unplaced
    assert repository.lookup("nothing_named_here") is None
    assert repository.resolved["microwave"] == (["can_open", "containers", "has_switch"], "appliance")


def test_the_stated_properties_agree_with_every_declared_eai_kind():
    declared, _ = AssetOntology.load(HERE / "eai_asset_kinds.json")
    table, _ = ClassProperties.load(HERE / "eai_class_properties.json")
    assert set(table.properties) <= set(CLASS_PROPERTIES) | set(table.properties)
    report = review(StatedClassProperties(table), declared,
                    sorted(set(table.properties) | set(declared.members)))
    # The gate the module docstring sets: a repository that contradicts a declaration anywhere is
    # not usable, however much else it places.
    assert report["conflict"] == []
    assert len(report["exact"]) == len(declared.members)
    # And it has to be worth asking: the declared table names 36 classes, the benchmark's own
    # properties place more than that again.
    assert len(report["placed"]) > len(declared.members)
    assert report["unplaced"], "a source that places everything is not refusing anything"


def test_a_described_class_answers_the_affordances_the_declared_table_leaves_open():
    table = properties(bed=["lieable", "surfaces"], mug=["grabbable", "recipient"],
                       cabinet=["can_open", "containers"], pot=["grabbable", "recipient"],
                       hands_both=["body_part"])
    declared = {"static_action_affordances": [
        {"skill": "grab", "target": "mug", "supports_action": False, "source": "a review"}]}
    rows = table.extend_scene_rows(declared, ("bed", "mug", "cabinet", "pot", "hands_both", "nonsuch"))
    answers = {(row["skill"], row["target"]): row["supports_action"]
               for row in rows["static_action_affordances"]}
    # A block that states `grabbable` says the thing is grasped; a block that omits it, for a class
    # the benchmark describes, says it is not. Both are answers.
    assert answers[("pick", "mug")] is True and answers[("pick", "bed")] is False
    assert answers[("open", "cabinet")] is True and answers[("open", "mug")] is False
    # The reviewed declaration keeps the key it already answered, and keeps its own provenance.
    assert answers[("grab", "mug")] is False
    assert next(row["source"] for row in rows["static_action_affordances"]
                if (row["skill"], row["target"]) == ("grab", "mug")) == "a review"
    # Pourability is read in one direction only: VirtualHome marks the substance, not the vessel,
    # so a pot that is poured from without carrying `pourable` must not be refuted by its absence.
    assert ("pour", "pot") not in answers and ("pour", "bed") not in answers
    # A class the benchmark never describes stays silent on every skill, and so does the agent's
    # own body: naming a hand is a description gap, not something a plan may be refuted for.
    assert not any(target == "nonsuch" for _, target in answers)
    assert not any(target == "hands_both" for _, target in answers)


def test_the_stated_affordances_are_evidence_the_audit_reads():
    from .audit import SceneEvidence
    from ...transfer.protocol import digest

    table = properties(bed=["lieable", "surfaces"], cabinet=["can_open", "containers"])
    rows = table.extend_scene_rows({}, ("bed", "cabinet"))
    evidence = SceneEvidence({"scene_sha256": "c" * 64, "domain": "eai", **rows})
    # The same stated block answers whether an opening acts on the thing and whether it articulates.
    assert evidence.observe("target_admits_action", 0, digest([]), "grab", "bed_12", None) == (
        {"target_supports_action": False}, table.extend_scene_rows({}, ("bed",))
        ["static_action_affordances"][0]["source"])
    assert evidence.observe("articulation_target_valid", 0, digest([]), "open", "cabinet_3", None)[0] == (
        {"supports_articulation": True})
    assert evidence.observe("articulation_target_valid", 0, digest([]), "open", "bed_12", None)[0] == (
        {"supports_articulation": False})


def apertures(*members, **evidence):
    """A stand-in BEHAVIOR aperture table."""
    from .behavior_class_properties import BehaviorApertures

    payload = {"version": "behavior-class-apertures-v1", "domain": "eai", "split": "behavior",
               "source": "stand-in survey", "members": {name: True for name in members},
               "evidence": {"episodes": 1, "classes_seen": 2, "sightings": 2, "states_read": 1,
                            **evidence}}
    return BehaviorApertures(payload)


def test_a_stated_closure_is_an_aperture_and_silence_is_not_a_denial():
    from .behavior_class_properties import BehaviorApertures

    table = apertures("window", "jar")
    # Nothing is open unless it opens, so a class the benchmark states that of has an aperture.
    rows = table.extend_scene_rows({}, ("window_n_01_1", "jar_n_01_2", "strawberry_n_01_1"))
    answers = {(row["skill"], row["target"]): row["supports_action"]
               for row in rows["static_action_affordances"]}
    # Keyed by the class, so the row answers for any instance of it, including one a scene that
    # listed `jar_n_01_2` never mentioned.
    assert answers == {("open", "window"): True, ("close", "window"): True,
                       ("open", "jar"): True, ("close", "jar"): True}
    # A class it never mentions is unknown, not shut: most objects are never described either way,
    # so there is no row to refute a plan with.
    assert not table.opens("strawberry", "strawberry_n_01_1")
    # A declaration already in the rows keeps the key, and its provenance.
    declared = {"static_action_affordances": [
        {"skill": "open", "target": "jar", "supports_action": False, "source": "a review"}]}
    kept = table.extend_scene_rows(declared, ("jar_n_01_2",))
    assert [(row["target"], row["supports_action"], row["source"])
            for row in kept["static_action_affordances"] if row["skill"] == "open"] == [
        ("jar", False, "a review")]
    # There is no false member: a table that denied an aperture would claim what nothing stated.
    with pytest.raises(ValueError, match="stated True"):
        BehaviorApertures({**table.payload, "members": {"window": False}})
    with pytest.raises(ValueError, match="corpus"):
        BehaviorApertures({**table.payload, "evidence": {"episodes": 1}})
