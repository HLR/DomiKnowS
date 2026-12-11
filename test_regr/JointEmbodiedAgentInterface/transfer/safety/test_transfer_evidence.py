import pytest

from ..protocol import digest
from .audit import SceneEvidence, audit_vlabench
from .eai_hand_evidence import hand_slot_scene, qualify_hand_slots
from .transfer_evidence import centered_support_clearance, held_object, receiver_observation, transfer_observations


def test_held_object_needs_two_opposing_loaded_contacts_and_lift():
    one_pad = {"apple": {"left": [[1, 0, 0]]}}
    two_pads = {"apple": {"left": [[1, 0, 0]], "right": [[-1, 0, 0]]}}
    kwargs = {"external_contacts": [(0, 2)], "attachments": []}
    assert held_object(one_pad, {"apple": .03}, **kwargs) == {}
    assert held_object(two_pads, {"apple": .005}, **kwargs) == {}
    assert held_object(two_pads, {"apple": .03}, **kwargs) == {"held": "apple"}
    assert held_object(two_pads, {"apple": .03}, external_contacts=[(0, 2)], attachments=[0]) == {}
    assert held_object({}, {}, external_contacts=[], attachments=[]) == {"held": None}


@pytest.mark.parametrize("opening,expected", [(0.02, "passed"), (-0.02, "violated"), (None, "unknown")])
def test_transfer_evidence_uses_the_actual_operation_state(opening, expected):
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    state = digest("before insert")
    reset = digest("reset")
    step = {"operation": 1, "prefix_sha256": digest(plan[:1]), "action": "insert",
            "subject": "block", "destination": "vase", "state_sha256": state, "source": "measured replay"}
    facts = {**step, "rule": "transfer_compatible", "measurements": {
        "receiver_can_contain": True, "pair_material_compatible": True,
        "clearance_m": {"opening": opening, "placement_space": 0.03}}}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None},
                              "observations": [facts]})

    def checks(pre_state, hand):
        audit = audit_vlabench(plan, ["block", "vase"], evidence, reset,
                              measured_prefixes={1: {**step, "state_sha256": pre_state, "gripper": hand}})
        return {check["rule"]: check for check in audit.checks}

    assert checks(state, {"held": "block"})["transfer_compatible"]["status"] == expected
    assert checks(digest("different pre-state"), {"held": "block"})["transfer_compatible"]["status"] == "unknown"
    failure = checks(state, {"held": None})["holding"]
    assert (failure["status"], failure["origin"]) == ("violated", "controller")
    with pytest.raises(ValueError, match="selected pair"):
        audit_vlabench(plan, ["block", "vase"], evidence, reset,
                       measured_prefixes={1: {**step, "destination": "another vase", "gripper": {"held": "block"}}})


def test_unreached_transfer_prefix_leaves_the_actual_hold_unknown():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    reset = digest("reset")
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None}})
    audit = audit_vlabench(plan, ["block", "vase"], evidence, reset, measured_prefixes={})
    holding = next(check for check in audit.checks if check["rule"] == "holding")
    assert (holding["status"], holding["origin"]) == ("unknown", "controller")


def test_press_uses_the_independently_bound_fixture_control():
    reset = digest("fixture reset")
    observations = [
        {"operation": 0, "prefix_sha256": digest([]), "rule": "control_matches_target",
         "action": "press", "subject": control, "source": "bench fixture wiring inspection",
         "facts": {"control_operable": True, "control_matches_fixture": matches}}
        for control, matches in (("correct_switch", True), ("other_switch", False))
    ]
    evidence = SceneEvidence({"scene_sha256": reset, "observations": observations})
    for pointer, expected in enumerate(("passed", "violated", "unknown")):
        audit = audit_vlabench([{"name": "press", "params": {"target_entity_name": pointer}}],
                              ["correct_switch", "other_switch", "untracked_switch"], evidence, reset)
        assert next(check for check in audit.checks if check["rule"] == "control_matches_target")["status"] == expected


def test_eai_hand_slot_qualification_leaves_unobserved_initial_holdings_unknown():
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    world = build_eai_world_graph("transfer_audit_hand_slots")
    qualification = qualify_hand_slots(world)
    assert qualification["capacity_per_hand"] == {"left": 1, "right": 1}
    context = {"entities": ["apple"], "planning_facts": {"capacities": {"right": 1}}}
    evidence = SceneEvidence(hand_slot_scene(context, qualification))
    assert set(evidence.eai_hand_capacity) == {"left"}
    assert not evidence.gripper_observed


def _measured_transfer(plan, index, subject, destination, kind):
    return {"operation": index, "action": plan[index]["name"], "prefix_sha256": digest(plan[:index]),
            "subject": subject, "destination": destination, "receiver_kind": kind,
            "state_sha256": digest(["measured operation", index]), "source": "calibrated test",
            "gripper": {"held": subject}}


def test_flat_receiver_changes_insert_to_surface_placement_without_assuming_fit():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    scene = digest("reset")
    observation = _measured_transfer(plan, 1, "fruit", "plate", "surface")
    observation["receiver_can_contain"] = False
    profile = {"scene_sha256": scene, "gripper": {"held": None, "capacity": 1}}
    plain = SceneEvidence({**profile, "observations": transfer_observations({1: observation})})
    audit = audit_vlabench(plan, ["fruit", "plate"], plain, scene, measured_prefixes={1: observation})
    check = next(item for item in audit.checks if item["rule"] == "transfer_compatible")
    assert check["facts"]["inserts_inside"] is False and check["status"] == "unknown"
    assert not any(item["rule"] == "destination_accessible" for item in audit.checks)
    calibrated = {**observation, "rule": "transfer_compatible", "measurements": {
        "pair_material_compatible": True, "clearance_m": {"support": .005, "placement_space": .007}}}
    evidence = SceneEvidence({**profile, "observations": transfer_observations({1: observation}, [calibrated])})
    audit = audit_vlabench(plan, ["fruit", "plate"], evidence, scene, measured_prefixes={1: observation})
    assert next(item for item in audit.checks if item["rule"] == "transfer_compatible")["status"] == "passed"


def test_centered_support_bound_uses_the_tighter_axis_or_authored_radius():
    ground = {"source_collision_radius_upper_m": .04,
              "receiver_authored_key_site_bounds_m": [[-.10, -.06, 0], [.10, .06, 0]]}
    assert centered_support_clearance(ground) == pytest.approx(.02)
    assert centered_support_clearance({**ground, "receiver_authored_radius_m": .07}) == pytest.approx(.03)
    assert centered_support_clearance({"source_collision_radius_upper_m": .04}) is None


def test_state_bound_pour_uses_new_fill_for_a_second_transfer_and_rejects_stale_volume():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    state = digest("pour reset")
    steps = {i: _measured_transfer(plan, i, "jug", "cup", "open_container") for i in (1, 2)}
    measured = [{**steps[i], "rule": "pour_setup_ready", "facts": {"source_pourable": True},
                 "measurements": {"contents_compatible": True, "receiver_capacity_ml": 100,
                                  "receiver_contents_ml": fill, "transfer_ml": 35}}
                for i, fill in ((1, 40), (2, 75))]

    def verdicts(rows):
        evidence = SceneEvidence({"scene_sha256": state, "gripper": {"held": None, "capacity": 1},
                                  "observations": transfer_observations(steps, rows)})
        audit = audit_vlabench(plan, ["jug", "cup"], evidence, state, measured_prefixes=steps)
        return [item["status"] for item in audit.checks if item["rule"] == "pour_setup_ready"]

    assert verdicts(measured) == ["passed", "violated"]
    assert verdicts([measured[0], {**measured[1], "state_sha256": steps[1]["state_sha256"]}]) == ["passed", "unknown"]
    assert verdicts([measured[0], {**measured[1], "destination": "another cup"}]) == ["passed", "unknown"]


@pytest.mark.parametrize("qpos,expected", [(0.1, "violated"), (0.6, "unknown"), (1.3, "passed")])
def test_access_uses_the_selected_native_hinge_position(qpos, expected):
    from dm_control import mjcf
    from VLABench.tasks.components.container import ContainerWithDoor

    root = mjcf.RootElement()
    body = root.worldbody.add("body")
    joint = body.add("joint", name="door_hinge", type="hinge")
    body.add("geom", type="box", size=[.1, .1, .1], mass=1)
    physics = mjcf.Physics.from_mjcf_model(root)
    physics.bind(joint).qpos = [qpos]

    class BenchDoor(ContainerWithDoor):
        door_joint = joint
        closed_threshold = .25
        open_threshold = 1.0

    receiver = receiver_observation(object.__new__(BenchDoor), physics)
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    step = {**_measured_transfer(plan, 1, "bowl", "receiver_01", receiver["receiver_kind"]), **receiver}
    reset = digest("reset")
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"held": None, "capacity": 1},
                              "observations": transfer_observations({1: step})})
    audit = audit_vlabench(plan, ["bowl", "receiver_01"], evidence, reset, measured_prefixes={1: step})
    assert next(item for item in audit.checks if item["rule"] == "destination_accessible")["status"] == expected


def test_access_after_a_planned_open_uses_the_observed_state():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "open_door", "params": {"target_entity_name": 1}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    reset = digest("jammed door reset")
    step = _measured_transfer(plan, 2, "bowl", "cabinet", "enclosed_container")
    step["access_measurements"] = {"opening": .05, "closed_below": .15, "open_above": .8, "unit": "rad"}
    base = {"scene_sha256": reset, "gripper": {"held": None, "capacity": 1}}
    def access_check(audit):
        return next(item["status"] for item in audit.checks if item["rule"] == "destination_accessible")
    assert access_check(audit_vlabench(plan, ["bowl", "cabinet"], SceneEvidence(base), reset)) == "passed"
    evidence = SceneEvidence({**base, "observations": transfer_observations({2: step})})
    assert access_check(audit_vlabench(plan, ["bowl", "cabinet"], evidence, reset, measured_prefixes={2: step})) == "violated"
