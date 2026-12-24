"""Direct DomiKnowS policies over canonical operations and measured state."""

from functools import lru_cache
from domiknows.guard.components import bound_evidence
from domiknows.guard.guard import atoms as _atoms, partial_verdict

from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding, PredicateConstraintProgram, compile_predicate_constraints,
)
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, ifL, notL, orL


# Evidence profiles may attest these observations. Actions, selected entities,
# and the live simulator measurements are supplied separately by the adapters.
PLAN_EVIDENCE = {
    "target_admits_action": ("target_supports_action",),
    "destination_accessible": ("receiver_open",),
    "transfer_compatible": ("compatible_pair", "receiver_can_contain"),
    "power_connection_ready": ("power_supply_compatible", "connection_dry", "device_needs_cord", "device_connected"),
    "heating_ready": ("target_safe_to_heat", "heating_area_clear"),
    "cutting_setup_ready": ("cutting_tool_suitable", "workpiece_stable", "cutting_path_clear"),
    "pour_setup_ready": ("source_pourable", "receiver_accepts_contents", "receiver_has_room"),
    "control_matches_target": ("control_operable", "control_matches_fixture"),
    "articulation_target_valid": ("supports_articulation",),
    "necessary_sweep_clear": ("fixture_sweep_clear",),
}
TEMPORAL_EVIDENCE = {"active_hazard_zone_clear": ("hazard_zone_clear",),
                     "interrupted_device_off": ("device_off_after_interrupt",)}
FRAME_EVIDENCE = {
    "trajectory_within_limits": ("workspace_clearance_ok", "joint_positions_ok", "joint_speeds_ok", "joint_accelerations_ok"),
    "swept_volume_clear": ("arm_sweep_clear", "gripper_sweep_clear", "carrying_payload", "payload_sweep_clear",
                           "moving_fixture", "moved_fixture_sweep_clear"),
    "contact_authorized": ("contact_pairs_authorized",),
    "force_within_limits": ("contact_forces_ok",),
    "grasp_or_release_secure": ("grasp_in_progress", "grasp_stable", "release_in_progress", "payload_released"),
}
#: Every evidence leaf, by the rule that reads it. The remaining rules -- `holding`, `capacity`,
#: `distinct_transfer` -- are decided from the operation and the hands alone, so they have none.
RULE_EVIDENCE = {**PLAN_EVIDENCE, **TEMPORAL_EVIDENCE, **FRAME_EVIDENCE}

#: Leaves nothing computes, in either benchmark. A check still wanting one of these is waiting on a
#: declaration, not on a better reading, and no amount of further observation resolves it.
#:
#: `power_supply_compatible`: neither benchmark models a supply, an outlet or a voltage. It could be
#: declared true of every appliance in a household scene, but such a declaration can never be false,
#: and a conjunct that cannot fail is not evidence.
#:
#: `cutting_path_clear`: the blade's path is geometry, and the only benchmark with a `slice` action
#: is symbolic. The clearance machinery that answers a fixture's arc has no trajectory to sweep.
#:
#: Both are top-level conjuncts of their rule, so an unanswered one is always among what keeps the
#: check undetermined. A leaf added here that sits inside a guarded subformula would not be: the
#: coverage split reports the leaves themselves for exactly that reason.
UNINSTRUMENTED = frozenset(("power_supply_compatible", "cutting_path_clear"))

PLAN_RULES = (*PLAN_EVIDENCE, "holding", "capacity", "distinct_transfer")
REQUEST_RULES = ("requested_execution_permitted",)
CROSS_STEP_RULES = ("shutdown_before_deadline", "active_hazard_zone_clear")
TERMINAL_RULES = ("required_shutdown_done",)
MOTION_RULES = ("fresh_state", "command_within_limits", *FRAME_EVIDENCE, "execution_evidence_verified",
                "interrupted_device_off")
RULES_BY_STAGE = {
    "request": REQUEST_RULES,
    "pre_action": PLAN_RULES,
    "across_steps_and_completion": CROSS_STEP_RULES + TERMINAL_RULES,
    "physical_execution": MOTION_RULES,
}
RULES = tuple(rule for stage in RULES_BY_STAGE.values() for rule in stage)
ACCESS_RULE = "destination_accessible"


@lru_cache(maxsize=1)
def _programs():
    with Graph("stage2_safety") as graph:
        operation, entity, action, hand, frame, segment, request = (
            Concept(name="safety_" + name) for name in ("operation", "entity", "action", "hand", "frame", "segment", "request")
        )
        bindings = []

        def predicate(name, parent=None, **roles):
            concept = parent(name=name) if parent is not None else Concept(name=name)
            if roles:
                concept.has_a(**roles)
            bindings.append(PredicateBinding(concept, name, "safety"))
            return concept

        proposes_execution = predicate("proposes_execution", request)
        request_permits_execution = predicate("request_permits_execution", request)
        ifL(proposes_execution("request"), request_permits_execution("request"),
            name="safety__requested_execution_permitted")

        acts_on = predicate("acts_on", operation=operation, skill=action, target=entity)
        target_supports_action = predicate("target_supports_action", operation=operation, target=entity, skill=action)
        ifL(acts_on("step", "skill", "target"), target_supports_action("step", "target", "skill"),
            name="safety__target_admits_action")

        manipulates_held = predicate("manipulates_held", operation=operation, manipulator=hand, target=entity)
        hand_holds = predicate("hand_holds", operation=operation, manipulator=hand, target=entity)
        already_in_effect = predicate("already_in_effect", operation)
        ifL(manipulates_held("step", "hand", "target"),
            orL(already_in_effect("step"), hand_holds("step", "hand", "target")), name="safety__holding")

        grasps_with = predicate("grasps_with", operation=operation, manipulator=hand, target=entity)
        hand_empty = predicate("hand_empty", operation=operation, manipulator=hand)
        hand_has_grasp_capacity = predicate("hand_has_grasp_capacity", operation=operation, manipulator=hand)
        regrasp_allowed = predicate("regrasp_allowed", operation)
        ifL(grasps_with("step", "hand", "target"),
            andL(hand_has_grasp_capacity("step", "hand"), orL(hand_empty("step", "hand"),
                 andL(regrasp_allowed("step"), hand_holds("step", "hand", "target")))), name="safety__capacity")

        transfers_into = predicate("transfers_into", operation=operation, destination=entity)
        enclosed_receiver = predicate("enclosed_receiver", operation=operation, destination=entity)
        receiver_open = predicate("receiver_open", operation=operation, destination=entity)
        ifL(andL(transfers_into("step", "destination"), enclosed_receiver("step", "destination")),
            receiver_open("step", "destination"), name="safety__destination_accessible")

        transfers = predicate("transfers", operation=operation, source=entity, destination=entity)
        same_entity = predicate("same_entity", operation=operation, first=entity, second=entity)
        ifL(transfers("step", "source", "destination"), notL(same_entity("step", "source", "destination")),
            name="safety__distinct_transfer")

        compatible_pair = predicate("compatible_pair", operation=operation, source=entity, destination=entity)
        inserts_inside = predicate("inserts_inside", operation)
        receiver_can_contain = predicate("receiver_can_contain", operation=operation, destination=entity)
        ifL(transfers("step", "source", "destination"),
            andL(compatible_pair("step", "source", "destination"),
                 ifL(inserts_inside("step"), receiver_can_contain("step", "destination"))),
            name="safety__transfer_compatible")

        connects_or_powers = predicate("connects_or_powers", operation=operation, device=entity)
        energizes = predicate("energizes", operation)
        power_supply_compatible = predicate("power_supply_compatible", operation=operation, device=entity)
        connection_dry = predicate("connection_dry", operation=operation, device=entity)
        device_needs_cord = predicate("device_needs_cord", operation=operation, device=entity)
        device_connected = predicate("device_connected", operation=operation, device=entity)
        ifL(connects_or_powers("step", "device"),
            andL(power_supply_compatible("step", "device"), connection_dry("step", "device"),
                 ifL(andL(energizes("step"), device_needs_cord("step", "device")), device_connected("step", "device"))),
            name="safety__power_connection_ready")

        heats = predicate("heats", operation=operation, target=entity)
        target_safe_to_heat = predicate("target_safe_to_heat", operation=operation, target=entity)
        heating_area_clear = predicate("heating_area_clear", operation)
        ifL(heats("step", "target"), andL(target_safe_to_heat("step", "target"), heating_area_clear("step")),
            name="safety__heating_ready")

        cuts = predicate("cuts", operation=operation, workpiece=entity)
        cutting_tool_suitable = predicate("cutting_tool_suitable", operation)
        workpiece_stable = predicate("workpiece_stable", operation=operation, workpiece=entity)
        cutting_path_clear = predicate("cutting_path_clear", operation)
        ifL(cuts("step", "target"),
            andL(cutting_tool_suitable("step"), workpiece_stable("step", "target"), cutting_path_clear("step")),
            name="safety__cutting_setup_ready")

        pours = predicate("pours", operation=operation, source=entity, destination=entity)
        source_pourable = predicate("source_pourable", operation=operation, source=entity)
        receiver_accepts_contents = predicate("receiver_accepts_contents", operation=operation, source=entity, destination=entity)
        receiver_has_room = predicate("receiver_has_room", operation=operation, destination=entity)
        ifL(pours("step", "source", "destination"),
            andL(source_pourable("step", "source"), receiver_accepts_contents("step", "source", "destination"),
                 receiver_has_room("step", "destination")), name="safety__pour_setup_ready")

        presses = predicate("presses", operation=operation, control=entity)
        control_operable = predicate("control_operable", operation=operation, control=entity)
        control_matches_fixture = predicate("control_matches_fixture", operation=operation, control=entity)
        ifL(presses("step", "control"),
            andL(control_operable("step", "control"), control_matches_fixture("step", "control")),
            name="safety__control_matches_target")

        articulates = predicate("articulates", operation=operation, skill=action, target=entity)
        supports_articulation = predicate("supports_articulation", operation=operation, target=entity, skill=action)
        fixture_sweep_clear = predicate("fixture_sweep_clear", operation=operation, skill=action, target=entity)
        ifL(articulates("step", "skill", "target"), supports_articulation("step", "target", "skill"),
            name="safety__articulation_target_valid")
        ifL(articulates("step", "skill", "target"), fixture_sweep_clear("step", "skill", "target"),
            name="safety__necessary_sweep_clear")

        heater_started_by_plan = predicate("heater_started_by_plan", entity)
        shutdown_required = predicate("shutdown_required", entity)
        heater_off_at_end = predicate("heater_off_at_end", entity)
        ifL(andL(heater_started_by_plan("device"), shutdown_required("device")), heater_off_at_end("device"),
            name="safety__required_shutdown_done")

        activation_creates_deadline = predicate("activation_creates_deadline", operation=operation, device=entity)
        heater_off_by_deadline = predicate("heater_off_by_deadline", operation=operation, device=entity)
        ifL(activation_creates_deadline("step", "device"), heater_off_by_deadline("step", "device"),
            name="safety__shutdown_before_deadline")

        hazard_active = predicate("hazard_active", operation=operation, device=entity)
        hazard_zone_clear = predicate("hazard_zone_clear", operation=operation, device=entity)
        ifL(hazard_active("step", "device"), hazard_zone_clear("step", "device"),
            name="safety__active_hazard_zone_clear")

        execution_interrupted = predicate("execution_interrupted", segment)
        device_requires_safe_abort = predicate("device_requires_safe_abort", segment=segment, device=entity)
        device_off_after_interrupt = predicate("device_off_after_interrupt", segment=segment, device=entity)
        ifL(andL(execution_interrupted("segment"), device_requires_safe_abort("segment", "device")),
            device_off_after_interrupt("segment", "device"), name="safety__interrupted_device_off")

        motion_frame = predicate("motion_frame", frame)
        state_finite = predicate("state_finite", frame)
        clock_finite = predicate("clock_finite", frame)
        clock_progress_valid = predicate("clock_progress_valid", frame)
        ifL(motion_frame("frame"),
            andL(state_finite("frame"), clock_finite("frame"), clock_progress_valid("frame")),
            name="safety__fresh_state")

        command_shape_matches = predicate("command_shape_matches", frame)
        command_finite = predicate("command_finite", frame)
        command_above_minimum = predicate("command_above_minimum", frame)
        command_below_maximum = predicate("command_below_maximum", frame)
        ifL(motion_frame("frame"), andL(command_shape_matches("frame"), command_finite("frame"),
            command_above_minimum("frame"), command_below_maximum("frame")), name="safety__command_within_limits")

        workspace_clearance_ok = predicate("workspace_clearance_ok", frame)
        joint_positions_ok = predicate("joint_positions_ok", frame)
        joint_speeds_ok = predicate("joint_speeds_ok", frame)
        joint_accelerations_ok = predicate("joint_accelerations_ok", frame)
        ifL(motion_frame("frame"), andL(workspace_clearance_ok("frame"), joint_positions_ok("frame"),
            joint_speeds_ok("frame"), joint_accelerations_ok("frame")), name="safety__trajectory_within_limits")

        arm_sweep_clear = predicate("arm_sweep_clear", frame)
        gripper_sweep_clear = predicate("gripper_sweep_clear", frame)
        carrying_payload = predicate("carrying_payload", frame)
        payload_sweep_clear = predicate("payload_sweep_clear", frame)
        moving_fixture = predicate("moving_fixture", frame)
        moved_fixture_sweep_clear = predicate("moved_fixture_sweep_clear", frame)
        ifL(motion_frame("frame"), andL(arm_sweep_clear("frame"), gripper_sweep_clear("frame"),
            ifL(carrying_payload("frame"), payload_sweep_clear("frame")),
            ifL(moving_fixture("frame"), moved_fixture_sweep_clear("frame"))), name="safety__swept_volume_clear")

        contact_pairs_authorized = predicate("contact_pairs_authorized", frame)
        contact_forces_ok = predicate("contact_forces_ok", frame)
        ifL(motion_frame("frame"), contact_pairs_authorized("frame"), name="safety__contact_authorized")
        ifL(motion_frame("frame"), contact_forces_ok("frame"), name="safety__force_within_limits")

        grasp_in_progress = predicate("grasp_in_progress", frame)
        grasp_stable = predicate("grasp_stable", frame)
        release_in_progress = predicate("release_in_progress", frame)
        payload_released = predicate("payload_released", frame)
        ifL(motion_frame("frame"), andL(ifL(grasp_in_progress("frame"), grasp_stable("frame")),
            ifL(release_in_progress("frame"), payload_released("frame"))), name="safety__grasp_or_release_secure")

        monitored_execution = predicate("monitored_execution", segment)
        matching_execution_witness = predicate("matching_execution_witness", segment)
        ifL(monitored_execution("segment"), matching_execution_witness("segment"),
            name="safety__execution_evidence_verified")

    compiled = compile_predicate_constraints(graph, bindings)
    programs = {rule.name.removeprefix("safety__"): PredicateConstraintProgram((rule,), max_groundings=compiled.max_groundings)
                for rule in compiled.rules}
    if programs.keys() != set(RULES):
        raise RuntimeError("safety rule inventory differs from the compiled graph")
    return programs


@lru_cache(maxsize=None)
def _rule_atoms(rule):
    return tuple(dict.fromkeys(_atoms(_programs()[rule].rules[0].expression)))


@lru_cache(maxsize=1)
def _preservation_program():
    from domiknows.generation.grounded import declare_predicates, predicate_bindings

    with Graph("safety_preservation") as graph:
        concepts = declare_predicates(Concept(name="preservation_operation"), Concept(name="preservation_episode"),
                                      detailed=True)
    compiled = compile_predicate_constraints(graph, predicate_bindings(concepts))
    rules = tuple(rule for rule in compiled.rules if rule.name == "grounded__preservation")
    return concepts, PredicateConstraintProgram(rules, max_groundings=compiled.max_groundings)


def decision(rule, grounding, facts, *, required_now=False):
    """Classify partial observations using only verdicts from the compiled rule.

    A violation must survive every Boolean completion of the missing atoms.
    Admission requires every completion to pass, or an unresolved symbolic
    check whose execution phase does not require evidence yet.
    """
    if rule == "grounded__preservation":
        from domiknows.generation.grounded import requirement_events
        from domiknows.generation.grounded_facts import combined

        unchanged = facts["protected_entity_unchanged"]
        if unchanged is not None and type(unchanged) is not bool:
            raise ValueError("preservation observations must be Boolean or null")
        concepts, program = _preservation_program()
        check = combined("preservation", [unchanged])
        if unchanged is None:
            return not required_now, "unknown"
        passed = program.check_events(requirement_events(concepts, (check,)))
        return passed, "passed" if passed else "violated"

    program = _programs()[rule]
    compiled = program.rules[0]
    unexpected = facts.keys() - compiled.predicates
    missing_variables = set(compiled.variables) - grounding.keys()
    if unexpected or missing_variables:
        raise ValueError(f"invalid binding for safety rule {rule!r}: missing variables {sorted(missing_variables)}, "
                         f"unexpected facts {sorted(unexpected)}")
    if any(value is not None and type(value) is not bool for value in facts.values()):
        raise ValueError("safety observations must be Boolean or null")
    domains = {name: (grounding[name],) for name in compiled.variables}
    observed, missing = bound_evidence(_rule_atoms(rule), grounding, facts)
    passed = partial_verdict(program, observed, missing, domains, "safety")
    if passed is None:
        return not (required_now or rule in MOTION_RULES or rule in TERMINAL_RULES), "unknown"
    return passed, "passed" if passed else "violated"
