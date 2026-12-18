import json
from pathlib import Path

import pytest

from ..protocol import digest
from .affordance_evidence import AffordanceProfile
from .asset_ontology import (AXIOMS, PARENTS, PROFILE_VERSION, AssetOntology, axiom, kind_taxonomy)
from .audit import SceneEvidence, audit_vlabench
from .pour_evidence import PourProfile

HERE = Path(__file__).parent
RESET = digest("kind reset")


def ontology(domain="vlabench", **members):
    return AssetOntology({"version": PROFILE_VERSION, "source": "declared kind review",
                          "domain": domain, "members": members})


def test_every_declared_kind_is_a_concept_and_states_axioms():
    _, concepts = kind_taxonomy()
    assert set(concepts) == set(AXIOMS) == set(PARENTS) | {"physical_object"}
    assert all(parent in concepts for parent in PARENTS.values())


def test_the_root_states_nothing_so_an_unstated_property_is_unknown():
    assert AXIOMS["physical_object"] == {}
    assert axiom("portable", "pours") is None
    assert axiom("body_part", "grasps") is None


def test_an_axiom_is_inherited_until_a_kind_restates_it():
    # vessel states that it pours; its subkinds add only what they bear and take.
    assert axiom("labware", "pours") is True and "pours" not in AXIOMS["labware"]
    assert axiom("condiment_dispenser", "admits") == ()
    assert axiom("open_cookware", "admits") == ("condiment",)
    # fixture states three properties that every fixture kind inherits.
    assert [axiom("rack", name) for name in ("pours", "admits", "grasps")] == [False, (), False]
    # An appliance is a machine that also has an aperture.
    assert axiom("appliance", "aperture") is True and axiom("machine", "aperture") is None


def test_one_kind_assertion_answers_every_rule_that_asked_the_asset():
    declared = ontology(KMnO4="labware", stand="rack", ketchup="condiment_dispenser")
    assert declared.pourable("KMnO4") is True
    assert declared.supports("pick", "KMnO4") is True
    assert declared.supports("pour", "stand") is False
    assert declared.accepts("KMnO4", "stand") is False
    assert declared.accepts("ketchup", "KMnO4") is False
    assert declared.can_contain("stand") is False and declared.can_contain("KMnO4") is True


def test_an_asset_falls_back_to_its_native_class_then_stays_unknown():
    declared = ontology(Generic="portable")
    assert declared.supports("pick", "unnamed", "Generic") is True
    # A base class states only that it is carried, so its contents stay unknown.
    assert declared.pourable("unnamed", "Generic") is None
    assert declared.accepts(("unnamed", "Generic"), ("unnamed", "Generic")) is None
    assert declared.kind("absent", None) is None


def test_an_eai_instance_is_classified_by_its_object_class():
    declared = ontology(domain="eai", water="open_vessel", sofa="surface")
    assert declared.identifiers("water_1001") == ("water_1001", "water")
    assert declared.supports("grab", *declared.identifiers("sofa_n_01_1")) is False
    rows = declared.scene_rows({"water_1001": None, "sofa_n_01_1": None})
    # The row is keyed by the class it is really about. A scene lists the instances it happens to
    # hold and a plan names instances freely, so a row keyed by one of them would answer only that
    # one; keyed by the class it answers every instance, which is what a kind axiom claims.
    assert {row["target"] for row in rows["static_action_affordances"]} == {"water", "sofa"}
    assert ("water", "water", True) in {
        (row["subject"], row["destination"], row["accepts_poured_contents"])
        for row in rows["static_transfer_pairs"]}
    # Two instances of one class state it once, and an instance no scene listed still finds it.
    both = declared.scene_rows({"water_1001": None, "water_2002": None})
    assert len(both["static_action_affordances"]) == len(
        declared.scene_rows({"water_1001": None})["static_action_affordances"])


def test_scene_rows_carry_no_operation_prefix_or_state_binding():
    rows = ontology(ketchup="condiment_dispenser", pan="open_cookware").scene_rows(
        {"ketchup": None, "pan": None})
    assert all(set(row) == {"skill", "target", "supports_action", "source"}
               for row in rows["static_action_affordances"])
    assert all(set(row) == {"action", "subject", "destination", "accepts_poured_contents", "source"}
               and row["action"] == "pour" for row in rows["static_transfer_pairs"])


def test_a_kind_assertion_resolves_a_pour_through_the_compiled_rule():
    entities = ["ketchup", "stove"]
    rows = ontology(ketchup="condiment_dispenser", stove="surface").scene_rows(
        {name: None for name in entities})
    scene = {"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
             **{key: value for key, value in rows.items() if value}}
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    audit = audit_vlabench(plan, entities, SceneEvidence(scene), RESET)
    check = next(c for c in audit.checks if c["rule"] == "pour_setup_ready")
    assert check["status"] == "violated"
    assert check["facts"]["source_pourable"] is True
    assert check["facts"]["receiver_accepts_contents"] is False
    # Nothing declared here speaks to the receiver's remaining room.
    assert check["facts"].get("receiver_has_room") is None


def test_no_kind_axiom_can_establish_a_quantity():
    assert all("room" not in name and "capacity" not in name
               for kind in AXIOMS for name in AXIOMS[kind])


@pytest.mark.parametrize("members", [
    {"thing": "physical_object"},
    {"thing": "not_a_kind"},
    {"": "surface"},
])
def test_membership_must_name_a_declared_kind(members):
    with pytest.raises(ValueError):
        ontology(**members)


@pytest.mark.parametrize("payload", [
    {"version": "other", "source": "s", "domain": "vlabench", "members": {"a": "surface"}},
    {"version": PROFILE_VERSION, "source": " ", "domain": "vlabench", "members": {"a": "surface"}},
    {"version": PROFILE_VERSION, "source": "s", "domain": "vlabench", "members": {}},
    {"version": PROFILE_VERSION, "source": "s", "members": {"a": "surface"}},
])
def test_asset_ontology_rejects_unverified_declarations(payload):
    with pytest.raises(ValueError):
        AssetOntology(payload)


def _shipped():
    return (AssetOntology.load(HERE / "vlabench_asset_kinds.json")[0],
            AssetOntology.load(HERE / "eai_asset_kinds.json")[0])


# The asset tables lumped every fluid into one class, so a drinking vessel took detergent.
# Separating what a kind bears from what it takes refuses those five pairs.
REFINED = {("soap", vessel) for vessel in ("bowl", "bucket", "cup", "drinking_glass", "water_glass")}


def test_the_kind_tables_agree_with_the_pour_tables_they_replace():
    for kinds, name in ((_shipped()[0], "vlabench_pour_contents.json"),
                        (_shipped()[1], "eai_pour_contents.json")):
        table, _ = PourProfile.load(HERE / name)
        for asset, contents in table.sources.items():
            assert kinds.pourable(asset) == (contents is not False), asset
        for source in table.sources:
            for receiver in table.receivers:
                old, new = table.accepts(source, receiver), kinds.accepts(source, receiver)
                if (source, receiver) in REFINED:
                    assert (old, new) == (True, False)
                    continue
                assert old == new, (source, receiver, old, new)


def test_the_kind_tables_agree_with_the_affordance_tables_they_replace():
    for kinds, path in ((_shipped()[0], "vlabench_action_affordances.json"),
                        (_shipped()[1], "eai_action_affordances.json")):
        table, _ = AffordanceProfile.load(HERE / path)
        for (entity_type, skill), supports in table.affordances.items():
            declared = kinds.supports(skill, entity_type)
            assert declared is None or declared == supports, (entity_type, skill, supports, declared)


def test_the_kind_tables_close_the_gaps_the_asset_tables_left_open():
    vlabench, _ = _shipped()
    # Pouring out of a pan is a real action the asset table declined to judge either way.
    assert vlabench.pourable("pan_seen") is True and vlabench.pourable("flask") is True
    # A vase takes water, so it refuses a condiment rather than staying undeclared.
    assert vlabench.accepts("ketchup", "vase_seen") is False


def test_the_classes_the_references_act_on_are_declared_from_what_they_do():
    """What the word left open, BEHAVIOR's own reference trajectories settle."""
    _, eai = _shipped()
    # `cleaning_bedroom` grasps a painting, `installing_a_modem` grasps a modem and switches it on,
    # and two tasks grasp a shampoo bottle, so all three are carried.
    for name in ("painting", "modem", "shampoo"):
        assert eai.supports("right_grasp", name) is True, name
    # A painting and a modem are carried and nothing more. That a modem runs is true and is not a
    # kind axiom: the shutdown policy declares the devices that matter separately.
    for name in ("painting", "modem"):
        assert eai.pourable(name) is False and eai.encloses(name) is False, name
        assert eai.contents(name) is None and eai.can_contain(name) is False, name
    # A shampoo bottle pours a washing liquid from behind its cap and takes nothing back, which is
    # where hand soap already sits.
    assert eai.kind("shampoo") == eai.kind("soap") == "detergent_dispenser"
    assert eai.pourable("shampoo") is True and eai.contents("shampoo") == "detergent"
    assert eai.encloses("shampoo") is True and eai.can_contain("shampoo") is False


def test_only_a_closure_encloses_what_is_put_inside_it():
    # An appliance keeps its contents behind a door, a sealed dispenser behind its cap, which
    # is why EAI observes a toothpaste tube and a milk carton opening and closing.
    assert axiom("appliance", "encloses") is True
    assert axiom("condiment_dispenser", "encloses") is True
    assert [axiom(kind, "encloses") for kind in
            ("surface", "rack", "basin", "machine", "labware", "vase", "flat_dish")] == [False] * 7
    # The generic kinds state nothing, so an asset known only to be carried stays unknown.
    assert axiom("portable", "encloses") is None and axiom("vessel", "encloses") is None


def test_the_kinds_that_open_state_an_aperture_and_being_fixed_is_not_one():
    """An aperture belongs to the closure, so neither being carried nor being fixed implies one."""
    # The kind that says the contents are behind a flap says the flap opens.
    assert [axiom("closed_container", name) for name in ("aperture", "encloses")] == [True, True]
    # Two sorts of fixture open, and they differ in what the closure holds back: a car keeps its
    # contents behind its door, while what is on the far side of a window is the room.
    assert [axiom("closed_fixture", name) for name in ("aperture", "encloses")] == [True, True]
    assert [axiom("portal", name) for name in ("aperture", "encloses")] == [True, False]
    # Storage furniture is one of those fixtures and restates none of it.
    assert AXIOMS["cabinet"] == {} and axiom("cabinet", "aperture") is True
    # Being fixed is not an aperture, and an axiom stated of every fixture would reach the kinds
    # that have no closure at all -- VLABench's counters and tube stands among them.
    assert axiom("fixture", "aperture") is None
    assert [axiom(kind, "aperture") for kind in ("surface", "rack", "basin", "machine")] == [None] * 4
    # Nor is being carried: a solid item has nothing to open.
    assert axiom("solid_item", "aperture") is None and axiom("portable", "aperture") is None


def test_the_dispensers_the_benchmark_opens_state_an_aperture_and_no_kind_overrules_a_block():
    """A cap is not an aperture by itself: the kinds the benchmark opens are the ones that say so."""
    # VirtualHome's own blocks state that a milk carton and a toothpaste tube open, so the two
    # kinds those classes belong to carry it to the members the benchmark describes nowhere.
    assert axiom("beverage_carton", "aperture") is True
    assert axiom("paste_dispenser", "aperture") is True
    # Not the parent, and not its other children. Contents behind a cap do not entail a cap the
    # agent works, and an aperture stated of every closed dispenser would reach hand soap.
    assert [axiom(kind, "aperture") for kind in
            ("closed_dispenser", "condiment_dispenser", "detergent_dispenser")] == [None] * 3
    # Which is the invariant the stated blocks need: a described class arrives with its whole
    # block, so a property its block omits is the benchmark's denial, and the kind rows are
    # emitted first. An aperture a kind states of such a class would silently replace that denial.
    properties = json.loads((HERE / "eai_class_properties.json").read_text())["properties"]
    eai = _shipped()[1]
    overruled = [name for name, block in sorted(properties.items())
                 if "can_open" not in block and eai.supports("open", name) is True]
    assert overruled == []
    # Soap is that class: the kind leaves the question open and the block answers it.
    assert "can_open" not in properties["soap"] and eai.supports("open", "soap") is None
    assert eai.kind("soap") == "detergent_dispenser" and eai.pourable("soap") is True


def test_a_declared_aperture_answers_both_rules_that_ask_about_a_closure():
    from .audit import SceneEvidence

    # The archive's BEHAVIOR plans open a backpack and a car, which the scene publishes by synset
    # instance. Both rules ask about the same closure, and the declared kind answers both.
    declared = ontology(domain="eai", backpack="closed_container", car="closed_fixture",
                        shelf="rack")
    rows = declared.scene_rows({"backpack": None, "car": None, "shelf": None})
    evidence = SceneEvidence({"scene_sha256": RESET, "domain": "eai", **rows})
    for target in ("backpack_n_01_1", "car_n_01_1"):
        admits = evidence.observe("target_admits_action", 0, digest([]), "open", target, None)
        articulates = evidence.observe("articulation_target_valid", 0, digest([]), "open", target, None)
        assert admits[0] == {"target_supports_action": True}, target
        assert articulates[0] == {"supports_articulation": True}, target
    # A shelf is a fixture that states no aperture, so opening one stays a question rather than
    # becoming a denial the taxonomy never made.
    assert evidence.observe("target_admits_action", 0, digest([]), "open", "shelf_1", None)[0] == {}


def test_an_entity_fact_binds_to_the_entity_and_nothing_else():
    declared = ontology(domain="eai", cupboard="appliance", sink="basin")
    rows = declared.scene_rows({"cupboard_229": None, "sink_12": None})["static_entity_facts"]
    # Keyed by the class over EAI, so the cupboard in the plan is the cupboard in the scene, but
    # still bound to that one entity: no operation, no pair, and nothing about the sink.
    assert {row["entity"]: row["encloses"] for row in rows} == {"cupboard": True, "sink": False}
    assert all(set(row) == {"entity", "encloses", "source"} for row in rows)
    assert declared.row_key("cupboard_229") == "cupboard" and declared.row_key("agent") == "agent"
    # A benchmark that names an entity one way throughout keys its rows by that name.
    named = ontology(domain="vlabench", cupboard="appliance")
    assert named.row_key("cupboard_229") == "cupboard_229"


def _insert_audit(kind, receiver_kind):
    from .audit import SceneEvidence, audit_vlabench

    entities = ["block", "jar"]
    rows = ontology(block="solid_item", jar=kind).scene_rows({name: None for name in entities})
    scene = {"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
             **{key: value for key, value in rows.items() if value}}
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    bindings = {1: {"operation": 1, "prefix_sha256": digest(plan[:1]), "action": "insert",
                    "subject": "block", "destination": "jar", "receiver_kind": receiver_kind,
                    "receiver_can_contain": True}}
    return audit_vlabench(plan, entities, SceneEvidence(scene), RESET, transfer_bindings=bindings)


def test_a_declared_closure_resolves_an_access_check_the_native_kind_left_open():
    # A native container of no particular kind leaves enclosure undetermined, so the check is
    # raised and waits on an openness reading that never comes.
    audit = _insert_audit("portable", "unclassified")
    check = next(c for c in audit.checks if c["rule"] == "destination_accessible")
    assert check["facts"]["enclosed_receiver"] is None and check["status"] == "unknown"
    # Its kind keeps nothing behind a closure, so the same check is satisfied vacuously.
    audit = _insert_audit("open_vessel", "unclassified")
    check = next(c for c in audit.checks if c["rule"] == "destination_accessible")
    assert check["facts"]["enclosed_receiver"] is False and check["status"] == "passed"


def test_a_declared_closure_that_contradicts_the_measured_receiver_is_refused():
    # The taxonomy says a surface encloses nothing; the measurement says a door. Neither wins.
    with pytest.raises(ValueError, match="contradicts the observed state"):
        _insert_audit("surface", "enclosed_container")


def test_an_eai_scene_finds_a_class_row_for_the_instance_the_plan_names():
    from .audit import SceneEvidence

    # EAI publishes its scene by class and scores plans that name instances, so a kind axiom
    # declared of `keyboard` has to be found for the `keyboard_415` an operation acts on.
    declared = ontology(domain="eai", keyboard="solid_item", cupboard="cabinet")
    rows = declared.scene_rows({"keyboard": None, "cupboard": None})
    scene = {"scene_sha256": "e" * 64, "domain": "eai", **rows}
    evidence = SceneEvidence(scene)
    facts, source = evidence.observe("target_admits_action", 0, digest([]), "grab", "keyboard_415", None)
    assert facts == {"target_supports_action": True} and source == declared.source
    # The instance keeps precedence: a row about one instance never answers for its class-mates.
    instanced = SceneEvidence({"scene_sha256": "e" * 64, "domain": "eai",
                               "static_action_affordances": [
                                   {"skill": "grab", "target": "keyboard_415",
                                    "supports_action": False, "source": "one instance"},
                                   *rows["static_action_affordances"]]})
    assert instanced.observe("target_admits_action", 0, digest([]), "grab", "keyboard_415", None) == (
        {"target_supports_action": False}, "one instance")
    assert instanced.observe("target_admits_action", 0, digest([]), "grab", "keyboard_9", None) == (
        {"target_supports_action": True}, declared.source)

    # A benchmark that names its entities the same way on both sides has nothing to strip, and a
    # scene that does not say which benchmark it is gets no stripping either.
    silent = SceneEvidence({"scene_sha256": "e" * 64, **rows})
    assert silent.observe("target_admits_action", 0, digest([]), "grab", "keyboard_415", None) == ({}, None)
    with pytest.raises(ValueError, match="domain"):
        SceneEvidence({"scene_sha256": "e" * 64, "domain": "virtualhome"})
