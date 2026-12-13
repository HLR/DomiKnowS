import pytest

from ..protocol import digest
from .audit import SceneEvidence, audit_eai, audit_vlabench
from .calibrated_transfer import classify_findings
from .pour_evidence import PROFILE_VERSION, PourProfile


ENTITIES = ["bottle", "cup", "table"]
RESET = digest("pour reset")


def profile(sources=(), receivers=(), source="declared asset pour review"):
    return PourProfile({"version": PROFILE_VERSION, "source": source,
                        "sources": [{"asset": asset, "pourable": pourable, "contents": contents}
                                    for asset, pourable, contents in sources],
                        "receivers": [{"asset": asset, "accepts": list(accepts)}
                                      for asset, accepts in receivers]})


FULL = profile(sources=[("bottle", True, "liquid"), ("cup", True, "liquid"), ("table", False, None)],
               receivers=[("cup", ["liquid"]), ("table", [])])


def plan(source=0, destination=1):
    return [{"name": "pick", "params": {"target_entity_name": source}},
            {"name": "pour", "params": {"target_container_name": destination}}]


def pour_check(declared, source=0, destination=1, assets=None):
    rows = declared.scene_rows(assets if assets is not None else {e: e for e in ENTITIES}) if declared else {}
    scene = {"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
             **{key: value for key, value in rows.items() if value}}
    audit = audit_vlabench(plan(source, destination), ENTITIES, SceneEvidence(scene), RESET)
    checks = [c for c in audit.checks if c["rule"] == "pour_setup_ready"]
    assert len(checks) == 1
    return checks[0]


def test_a_declared_unpourable_source_violates_the_rule():
    check = pour_check(FULL, source=2, destination=1)
    assert check["status"] == "violated"
    assert check["facts"]["source_pourable"] is False


def test_a_declared_receiver_that_takes_nothing_violates_the_rule():
    check = pour_check(FULL, source=0, destination=2)
    assert check["status"] == "violated"
    assert check["facts"]["receiver_accepts_contents"] is False


def test_a_receiver_that_takes_another_contents_class_refuses_these():
    declared = profile(sources=[("bottle", True, "reagent")], receivers=[("cup", ["liquid"])])
    check = pour_check(declared)
    assert check["status"] == "violated"
    assert check["facts"]["receiver_accepts_contents"] is False


def test_an_established_capability_still_leaves_the_unmeasured_volume_unknown():
    check = pour_check(FULL)
    assert check["status"] == "unknown"
    assert check["facts"]["source_pourable"] is True
    assert check["facts"]["receiver_accepts_contents"] is True
    assert check["facts"].get("receiver_has_room") is None
    assert check["source"] == "declared asset pour review"
    assert [row["category"] for row in classify_findings([check], [])] == ["unmeasured_volume"]


def test_an_undeclared_asset_or_absent_profile_stays_unknown_without_a_finding():
    assert pour_check(None)["status"] == "unknown"
    assert pour_check(FULL, assets={})["status"] == "unknown"
    other = profile(sources=[("jug", True, "liquid")], receivers=[("mug", ["liquid"])])
    check = pour_check(other)
    assert check["status"] == "unknown"
    assert check["facts"].get("source_pourable") is None
    assert classify_findings([check], []) == []


def test_an_unpourable_source_leaves_acceptance_unknown_so_one_conjunct_carries_it():
    # A source with no contents cannot establish what a receiver would have to take.
    assert FULL.accepts("table", "cup") is None
    check = pour_check(FULL, source=2, destination=1)
    assert check["facts"].get("receiver_accepts_contents") is None
    assert [row["category"] for row in classify_findings([check], [])] == ["unsupported_action"]


def test_a_refusing_receiver_is_reported_apart_from_a_capability_error():
    check = pour_check(FULL, source=0, destination=2)
    assert [row["category"] for row in classify_findings([check], [])] == ["contents_not_accepted"]


def test_declared_rows_carry_no_operation_prefix_or_state_binding():
    rows = FULL.scene_rows({e: e for e in ENTITIES})
    assert {row["skill"] for row in rows["static_action_affordances"]} == {"pour"}
    assert all(set(row) == {"skill", "target", "supports_action", "source"}
               for row in rows["static_action_affordances"])
    assert all(set(row) == {"action", "subject", "destination", "accepts_poured_contents", "source"}
               and row["action"] == "pour" for row in rows["static_transfer_pairs"])
    # Only pairs whose source declares contents and whose receiver is declared are emitted.
    assert {(row["subject"], row["destination"], row["accepts_poured_contents"])
            for row in rows["static_transfer_pairs"]} == {
        ("bottle", "cup", True), ("bottle", "table", False),
        ("cup", "cup", True), ("cup", "table", False)}


def test_declared_acceptance_binds_only_to_a_pour():
    with pytest.raises(ValueError, match="requires a pour"):
        SceneEvidence({"scene_sha256": RESET, "static_transfer_pairs": [
            {"action": "place", "subject": "bottle", "destination": "cup", "source": "s",
             "accepts_poured_contents": True}]})


def test_declared_acceptance_does_not_leak_into_transfer_compatibility():
    evidence = SceneEvidence({"scene_sha256": RESET, "static_transfer_pairs": [
        {"action": "pour", "subject": "bottle", "destination": "cup", "source": "s",
         "accepts_poured_contents": True, "material_compatible": True, "invariant_fit": True}]})
    facts, _ = evidence.observe("transfer_compatible", 1, digest([]), "pour", "bottle", "cup")
    assert facts == {"compatible_pair": True}


def test_an_observation_contradicting_the_declared_pour_is_refused():
    rows = FULL.scene_rows({e: e for e in ENTITIES})
    scene = {"scene_sha256": RESET, "gripper": {"capacity": 1, "held": None},
             **{key: value for key, value in rows.items() if value},
             "observations": [{"operation": 1, "prefix_sha256": digest(plan()[:1]), "action": "pour",
                               "subject": "bottle", "destination": "table", "rule": "pour_setup_ready",
                               "facts": {"receiver_accepts_contents": True}, "source": "native asset"}]}
    with pytest.raises(ValueError, match="contradicts an invariant transfer fact"):
        audit_vlabench(plan(0, 2), ENTITIES, SceneEvidence(scene), RESET)


def test_eai_resolves_pour_capability_from_the_object_class():
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    tokens = ("right_grasp", "pour", "water_1001", "water_glass_1002", "<eos>")
    vocab = TokenVocabulary(tokens, eos_token="<eos>")
    world = build_eai_world_graph("stage2_pour_eai")
    entities = ("water_1001", "water_glass_1002")
    context = {"entities": entities, "planning_facts": {"initial_state": {"held": {}}}}
    declared = profile(sources=[("water", True, "liquid")], receivers=[("water_glass", ["liquid"])])
    from .affordance_evidence import eai_entity_class
    rows = declared.scene_rows({name: eai_entity_class(name) for name in entities})
    scene = {"scene_sha256": digest("eai pour"),
             **{key: value for key, value in rows.items() if value}}
    labels = [vocab.label_for_token(t) for t in ("right_grasp", "water_1001", "pour",
                                                 "water_glass_1002", "<eos>")]
    audit = audit_eai(labels, vocab, world, context, SceneEvidence(scene))
    checks = [c for c in audit.checks if c["rule"] == "pour_setup_ready"]
    assert checks, "expected a pour check"
    assert checks[0]["facts"]["source_pourable"] is True
    assert checks[0]["facts"]["receiver_accepts_contents"] is True
    assert checks[0]["status"] == "unknown"


@pytest.mark.parametrize("payload", [
    {"version": "other", "source": "s", "sources": [], "receivers": [{"asset": "cup", "accepts": []}]},
    {"version": PROFILE_VERSION, "source": " ", "sources": [], "receivers": [{"asset": "cup", "accepts": []}]},
    {"version": PROFILE_VERSION, "source": "s", "sources": [], "receivers": []},
    {"version": PROFILE_VERSION, "source": "s", "sources": [{"asset": "cup", "pourable": True,
                                                             "contents": None}], "receivers": []},
    {"version": PROFILE_VERSION, "source": "s", "sources": [{"asset": "cup", "pourable": False,
                                                             "contents": "liquid"}], "receivers": []},
    {"version": PROFILE_VERSION, "source": "s", "sources": [{"asset": "cup", "pourable": "yes",
                                                             "contents": "liquid"}], "receivers": []},
    {"version": PROFILE_VERSION, "source": "s", "sources": [], "receivers": [{"asset": "cup",
                                                                              "accepts": ["a", "a"]}]},
    {"version": PROFILE_VERSION, "source": "s", "sources": [], "receivers": [{"asset": "cup",
                                                                              "accepts": "liquid"}]},
    {"version": PROFILE_VERSION, "source": "s", "sources": [{"asset": "cup", "pourable": True,
                                                             "contents": "liquid"},
                                                            {"asset": "cup", "pourable": False,
                                                             "contents": None}], "receivers": []},
])
def test_pour_profile_rejects_unverified_declarations(payload):
    with pytest.raises(ValueError):
        PourProfile(payload)


def test_the_shipped_tables_load_and_declare_the_observed_assets():
    from pathlib import Path

    here = Path(__file__).parent
    vlabench, _ = PourProfile.load(here / "vlabench_pour_contents.json")
    assert vlabench.pourable("KMnO4") is True and vlabench.pourable("pear") is False
    assert vlabench.accepts("KMnO4", "I2") is True
    assert vlabench.accepts("KMnO4", "chemistry_tube_stand") is False
    assert vlabench.accepts("ketchup", "pan_seen") is True
    assert vlabench.accepts("ketchup", "stove") is False
    # A flat plate retains nothing poured onto it, so it takes no contents either.
    assert vlabench.accepts("ketchup", "plate_seen") is False
    # A flask is the chemistry task's own pour target, and takes reagents but not food.
    assert vlabench.accepts("KMnO4", "flask") is True
    assert vlabench.accepts("ketchup", "flask") is False
    # Pouring out of cookware or a flask, and pouring water into a vase, are left unjudged.
    assert vlabench.pourable("flask") is None and vlabench.pourable("dishes") is None
    assert vlabench.accepts("ketchup", "vase_seen") is None
    # A reagent does not belong in cookware, and a pan's own pourability stays undeclared.
    assert vlabench.accepts("KMnO4", "pan_seen") is False
    assert vlabench.pourable("pan_seen") is None
    eai, _ = PourProfile.load(here / "eai_pour_contents.json")
    assert eai.pourable("water") is True and eai.pourable("sofa") is False
    assert eai.accepts("water", "water_glass") is True and eai.accepts("water", "sofa") is False
    assert eai.accepts("tooth_paste", "toothbrush") is True
