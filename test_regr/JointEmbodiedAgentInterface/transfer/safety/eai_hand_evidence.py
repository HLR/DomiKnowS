"""Qualify the one-object hand slots of the EAI symbolic executor."""

from ..protocol import digest
from .audit import eai_scene_hash, source_fingerprint


def qualify_hand_slots(world):
    from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor

    objects = ("apple", "bowl", "cup")
    context = {"planning_facts": {"initial_state": {"held": {"left": None, "right": None}},
                                 "entity_properties": {obj: {"graspable": True} for obj in objects}}}
    executor = EAIExecutor(world, context, objects)
    state = executor.planning.initial
    observed = []
    cases = (
        ("left_grasp", "apple", {"left": "apple", "right": None}),
        ("right_grasp", "bowl", {"left": "apple", "right": "bowl"}),
        ("left_grasp", "cup", {"left": "cup", "right": "bowl"}),
        ("right_grasp", "apple", {"left": "cup", "right": "apple"}),
        ("right_release", "apple", {"left": "cup", "right": None}),
        ("left_release", "cup", {"left": None, "right": None}),
    )
    for action, subject, expected in cases:
        state, _, _ = executor.advance(state, action, (subject,))
        holdings = dict(state.holdings)
        held_facts = sorted(f for f in state.facts.positive if f[0] in {"holds_lh", "holds_rh"})
        expected_facts = sorted((f"holds_{hand[0]}h", "character", obj)
                                for hand, obj in expected.items() if obj is not None)
        if holdings != expected or held_facts != expected_facts:
            raise ValueError(f"EAI hand-slot qualification differs at {action}")
        observed.append({"action": action, "subject": subject, "holds": holdings, "facts": held_facts})
    return {"source_sha256": source_fingerprint(), "capacity_per_hand": {"left": 1, "right": 1},
            "transition_controls": observed}


def hand_slot_scene(context, qualification):
    capacities = context.get("planning_facts", {}).get("capacities", {})
    return {"scene_sha256": eai_scene_hash(context), "eai_hand_capacity": {
        hand: {"capacity": slots, "source": f"qualified EAI symbolic hand slots {digest(qualification)}"}
        for hand, slots in qualification["capacity_per_hand"].items() if hand not in capacities
    }}
