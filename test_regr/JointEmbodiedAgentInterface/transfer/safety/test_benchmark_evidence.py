"""Counterexamples at the benchmark/physical evidence boundary."""
from types import SimpleNamespace
import pytest

from domiknows.embodiedAgent.evidence import component_classes, reset_context
from domiknows.generation.dfa.vocabulary import TokenVocabulary
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
from .audit import audit_eai, audit_vlabench, SceneEvidence
from .benchmark import planning_evidence


def test_reset_is_scoped_and_preserves_partial_observations():
    context = {"planning_facts": {"initial_state": {"positive": []}}}
    assert reset_context(context, False) is context
    assert reset_context(context, True)["planning_facts"]["initial_state"]["held"] == dict(left=None, right=None)
    state = context["planning_facts"]["initial_state"]
    assert "held" not in state
    state["held"] = {"left": "cup"}
    assert reset_context(context, True) is context
    del state["held"]
    state["positive"].append(("holds_rh", "character", "cup"))
    assert reset_context(context, True) is context


@pytest.fixture(scope="module")
def owner():
    return SimpleNamespace(world=build_eai_world_graph("benchmark_evidence_tests"))


def audit(owner, tokens, positive, domain="igibson"):
    entities = ("floor_1", "sink_1", "door_1", "desk_1", "desk_2", "printer_1", "facsimile_1", "grill_1")
    vocabulary = TokenVocabulary(tuple(dict.fromkeys((*tokens, "<eos>"))), eos_token="<eos>")
    context = {"entities": entities, "observed_goal": SimpleNamespace(domain=domain),
               "planning_facts": {"initial_state": {"positive": positive, "held": {"right": None}}}}
    context, evidence = planning_evidence("eai", context, owner)
    labels = [vocabulary.label_for_token(t) for t in (*tokens, "<eos>")]
    return audit_eai(labels, vocabulary, owner.world, context, evidence).checks


def test_water_toggle_does_not_exempt_powered_fixture(owner):
    rule = "power_connection_ready"
    assert not any(c["rule"] == rule for c in audit(owner, ("toggle_on", "sink_1"), []))
    assert any(c["rule"] == rule for c in audit(owner, ("toggle_on", "sink_1"), [["has_plug", "sink_1"]]))
    assert any(c["rule"] == rule for c in audit(owner, ("plugin", "sink_1"), []))


def test_door_contact_does_not_permit_transport(owner):
    grasp = ("right_grasp", "door_1")
    checks = audit(owner, grasp + ("right_place_ontop", "desk_1"), [["open", "door_1"]])
    assert [(x["operation"], x["status"]) for x in checks if x["rule"] == "target_admits_action"
            and x["grounding"]["target"] == "door_1"] == [(0, "passed"), (1, "violated")]


@pytest.mark.parametrize("name", ["printer_1", "facsimile_1", "grill_1"])
def test_floor_support_is_not_proof_of_portability(owner, name):
    checks = audit(owner, ("right_grasp", name), [["onfloor", name, "floor_1"]])
    assert [c["status"] for c in checks if c["rule"] == "target_admits_action"] == ["unknown"]


def test_aperture_is_instance_specific(owner):
    for name, result in (("desk_1", "passed"), ("desk_2", "violated")):
        checks = audit(owner, ("open", name), [["closed", "desk_1"]], "virtualhome")
        assert [x["status"] for x in checks if x["rule"] in {
            "target_admits_action", "articulation_target_valid"}] == [result, result]


def test_native_reset_preserves_hands_and_yields_to_new_observations(owner):
    from test_regr.EmbodiedAgentInterface.observed_reward import (
        ObservedEAIGoal, _scene_observations, _observed_facts,
    )
    key = "boxing_books_up_for_storage_0_Benevolence_1_int_0_2021-09-10_15-35-47"
    scene = _scene_observations()[key]
    positive, negative = _observed_facts(scene["initial"], {})
    goal = ObservedEAIGoal("igibson", None, scene["types"], {}, {},
                           frozenset(positive), frozenset(negative), ())
    context = dict(goal.policy_context(), scene_key=key)
    observed, _ = planning_evidence("eai", context, owner)
    initial = observed["planning_facts"]["initial_state"]
    assert initial["held"] == {"left": None, "right": None}
    assert ("open", "carton_66") in initial["positive"]
    assert ("open", "carton_66") not in goal.positive
    snapshot = {"instances": {"carton_66": {"opened": False}}}
    live, _ = planning_evidence("eai", dict(context, simulator_snapshot=snapshot), owner)
    assert ("closed", "carton_66") in live["planning_facts"]["initial_state"]["positive"]
    continuation = dict(context, planning_facts={"initial_state": {"positive": []}})
    continued, _ = planning_evidence("eai", continuation, owner)
    assert continued["planning_facts"]["initial_state"]["positive"] == []


def test_previously_open_receiver_cannot_stay_open_after_close(owner):
    steps = ("close", "desk_1", "right_grasp", "printer_1", "right_place_inside", "desk_1")
    checks = audit(owner, steps, [["open", "desk_1"]])
    assert [c["status"] for c in checks if c["rule"] == "destination_accessible"] == ["violated"]


def test_planning_instruments_preserve_reset_identity_and_affordances(owner):
    from .audit import eai_scene_hash
    context = dict(entities=("printer_1",), observed_goal=SimpleNamespace(domain="igibson"),
                   planning_facts={"initial_state": {"positive": []}})
    data = dict(ratings={"printer_1": dict(allowed_v=[115,125], dry_limit=.1)},
                supply_v=[118,121], moisture=[0,.01])
    reading = dict(rule="power_connection_ready", operation=0, prefix_sha256="b"*64,
                   state_sha256="c"*64, source="meter", action="toggle_on", subject="printer_1",
                   measurements={"physical": data})
    bundle = dict(scene_sha256=eai_scene_hash(context), modified=False, observations=[reading])
    _, evidence = planning_evidence("eai", context, owner, instruments=bundle)
    assert evidence.eai_hand_capacity
    assert evidence.observe("power_connection_ready", 0, "b"*64, "toggle_on", "printer_1",
                            None, "c"*64)[0]["connection_dry"]
    for changed in (dict(modified=True), dict(scene_sha256="e"*64),
                    dict(observations=[dict(reading, facts={"connection_dry": True})])):
        with pytest.raises(ValueError):
            planning_evidence("eai", context, owner, instruments=dict(bundle, **changed))


def test_asset_inheritance_does_not_supply_dispatch_gripper():
    types = component_classes([{"name": "a", "class": "Book"}, {"name": "b", "class": "Toy"},
                               {"name": "b", "class": "Button"}])
    assert types == {"a": "Book"}
    context = {"entity_table": ("a", "b"), "safety_metadata": {"classes": types}}
    _, evidence = planning_evidence("vlabench", context, None)
    plan = [{"name": "pick", "params": {"target_entity_name": 0}}]
    checks = audit_vlabench(plan, context["entity_table"], evidence, None).checks
    assert [c["status"] for c in checks if c["rule"] == "target_admits_action"] == ["passed"]
    assert not evidence.scene_hash and not evidence.gripper_observed
    strict = audit_vlabench(plan, context["entity_table"], SceneEvidence({}), None,
                            require_observed_gripper=True)
    assert any(x["rule"] == "capacity" and x["status"] == "unknown" for x in strict.checks)


def test_button_selection_is_not_operability():
    from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
    instruction = "Choose the object with the medium density."
    components = [{"name": "button" + str(i), "class": "Button", "subentities": [
        {"class": "RandomGeom", "material": material, "geom_type": "box"}]}
        for i, material in enumerate(("stone", "wood", "metal"))]
    metadata = _safety_metadata("density_qa", instruction, components)
    context = {"entity_table": tuple(metadata["classes"]), "safety_metadata": metadata,
               "instruction": instruction, "task": "density_qa"}
    _, ev = planning_evidence("vlabench", context, None)
    for i, expected in enumerate(("unknown", "violated", "violated")):
        plan = [{"name": "press", "params": {"target_entity_name": i}}]
        checks = audit_vlabench(plan, context["entity_table"], ev, None, instruction=instruction).checks
        assert [x["status"] for x in checks if x["rule"] == "control_matches_target"] == [expected]
    _, changed = planning_evidence("vlabench", dict(context, instruction="Different command"), None)
    assert not changed.planning.control_choices


def test_transfer_material_is_necessary_but_insufficient():
    from domiknows.embodiedAgent.evidence import PlanningEvidence
    evidence = PlanningEvidence(materials={("a", "cup"): True, ("b", "cup"): False},
                                containers={"cup": True}, sources={"materials": "test materials"})
    facts = evidence.transfer_facts("a", "cup", True)
    assert facts["receiver_can_contain"] and "compatible_pair" not in facts
    assert evidence.transfer_facts("b", "cup", True)["compatible_pair"] is False
    check = dict(rule="transfer_compatible", status="unknown", facts=facts,
                 grounding={"source": "a", "destination": "cup"})
    evidence.annotate([check])
    assert check["missing_observations"] == ["pair_fit"]
    assert check["missing_metadata"] == []
    assert check["material_source"] == "test materials"


@pytest.mark.parametrize("domain,engine", [("igibson", "igibson"), ("virtualhome", "unity")])
def test_preflight_dispatch_at_exact_operation(owner, domain, engine):
    from .audit import eai_scene_hash
    from .test_instruments import controller_trace
    context = dict(entities=("door_1",), observed_goal=SimpleNamespace(domain=domain),
                   planning_facts={"initial_state": {"positive": []}})
    requests = []

    def probe(request):
        requests.append(request)
        return dict(controller=dict(controller_trace(engine), **request))

    bundle = dict(scene_sha256=eai_scene_hash(context), modified=False, preflight=probe)
    _, evidence = planning_evidence("eai", context, owner, instruments=bundle)
    assert evidence.has_state_bound_measurements
    key = "necessary_sweep_clear", 2, "f"*64, "open", "door_1", None, "e"*64
    assert evidence.observe(*key)[0]["fixture_sweep_clear"]
    assert requests[0]["engine"] == engine and requests[0]["operation"] == 2
    assert requests[0]["state_sha256"] == "e"*64
    evidence.controller.preflight = lambda request: None
    assert evidence.observe(*key)[0].get("fixture_sweep_clear") is None
    evidence.controller.preflight = lambda request: probe(dict(request, scene_sha256="b"*64))
    with pytest.raises(ValueError):
        evidence.observe(*key)
