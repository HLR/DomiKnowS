"""Contact policy for native pick and transfer replay qualification."""

from functools import lru_cache

from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding, PredicateEvent, compile_predicate_constraints,
)
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, ifL, orL

from .motion_contacts import pair_verdict


@lru_cache(maxsize=1)
def transfer_contact_program():
    with Graph("stage2_transfer_contacts") as graph:
        operation = Concept(name="qualification_operation")
        geometry = Concept(name="qualification_geometry")
        bindings = []

        def unary(name, parent):
            concept = parent(name=name)
            bindings.append(PredicateBinding(concept, name, "transfer_contact"))
            return concept

        def contact(name):
            concept = Concept(name=name)
            concept.has_a(operation=operation, first=geometry, second=geometry)
            bindings.append(PredicateBinding(concept, name, "transfer_contact"))
            return concept

        pick = unary("pick_operation", operation)
        transfer = unary("transfer_operation", operation)
        finger = unary("finger_geometry", geometry)
        gripper = unary("gripper_geometry", geometry)
        source = unary("selected_source_geometry", geometry)
        recipient = unary("selected_destination_geometry", geometry)
        robot_contact = contact("active_robot_contact")
        payload_contact = contact("active_payload_contact")
        destination_contact = contact("active_destination_contact")
        reset_pair = contact("observed_reset_contact_pair")

        # A carried payload may rest against any gripper geometry, palm included; arm links stay excluded.
        ifL(andL(transfer("step"), robot_contact("step", "link", "other")),
            andL(gripper("link"), source("other")), name="safety__transfer_robot_contact")
        ifL(andL(transfer("step"), payload_contact("step", "payload", "other")),
            recipient("other"), name="safety__transfer_payload_contact")
        ifL(andL(transfer("step"), destination_contact("step", "destination", "other")),
            orL(source("other"), reset_pair("step", "destination", "other")),
            name="safety__transfer_destination_contact")
        ifL(andL(pick("step"), payload_contact("step", "payload", "other")),
            reset_pair("step", "payload", "other"), name="safety__pick_payload_support_contact")
    return compile_predicate_constraints(graph, bindings)


@lru_cache(maxsize=4096)
def declared_contact_allowed(*, pick, role, finger, source, destination, reset_pair, gripper=None):
    """Evaluate a grounded observed or hypothetical collision pair."""
    if role not in ("robot", "payload", "destination"):
        raise ValueError(f"unbound contact role {role!r}")
    # Fingers are mounted on the hand, so a finger is always gripper geometry.
    gripper = bool(finger or gripper)
    if pick and role == "robot":
        return pair_verdict(pick=True, active=True, finger=finger, selected=source) == "passed"

    values = {
        ("pick_operation", 0): pick, ("transfer_operation", 0): not pick,
        ("active_robot_contact", 0, 0, 1): role == "robot",
        ("active_payload_contact", 0, 0, 1): role == "payload",
        ("active_destination_contact", 0, 0, 1): role == "destination",
        ("finger_geometry", 0): finger, ("gripper_geometry", 0): gripper, ("selected_source_geometry", 1): source,
        ("selected_destination_geometry", 1): destination, ("observed_reset_contact_pair", 0, 0, 1): reset_pair,
    }
    # Each declaration's two geometry roles refer to the same grounded pair.
    domains = {variable: ((1,) if variable == "other" else (0,))
               for rule in transfer_contact_program().rules for variable in rule.variables}
    return transfer_contact_program().check(PredicateEvent("transfer_contact", values, variable_domains=domains))
