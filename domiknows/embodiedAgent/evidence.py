"""Planning evidence from benchmark inputs. Never a dispatch credential."""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping


def component_classes(components):
    """Keep only unambiguous asset identities, including nested components."""
    found = defaultdict(set)

    def visit(value):
        if isinstance(value, Mapping):
            name, kind = value.get("name"), value.get("class")
            if isinstance(name, str) and isinstance(kind, str):
                found[name].add(kind)
            for child in value.values():
                visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(components)
    return {name: next(iter(types)) for name, types in found.items() if len(types) == 1}


def supplement(rows, extras):
    """Fill absent declarations only, preserving more specific bindings."""
    for channel, keys in (("static_action_affordances", ("skill", "target")),
                          ("static_transfer_pairs", ("action", "subject", "destination"))):
        existing = {tuple(row[k] for k in keys) for row in rows[channel]}
        rows[channel].extend(row for row in extras.get(channel, ())
                             if tuple(row[k] for k in keys) not in existing)


def reset_context(context, verified):
    """Copy the observed reset for safety only. Never complete partial inventory."""
    facts = context.get("planning_facts") or {}
    initial = facts.get("initial_state") or {}
    if not verified or "held" in initial or any(
            x[0] in ("holds_lh", "holds_rh") for x in initial.get("positive", ())):
        return context
    return dict(context, planning_facts=dict(facts, initial_state=dict(
        initial, held={"left": None, "right": None})))


@dataclass
class PlanningEvidence:
    """Extra classifier answers that must not be used as live measurements."""
    water_controls: set = field(default_factory=set)
    contact_only: set = field(default_factory=set)
    tools: set = field(default_factory=set)
    controls: set = field(default_factory=set)
    fits: dict = field(default_factory=dict)
    control_choices: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    containers: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    uncertain_actions: dict = field(default_factory=dict)
    assisted_grasp: dict = field(default_factory=dict)
    placement: object = None

    def transfer_facts(self, source, destination, inside, *, reset_pair=False, witness=None):
        facts = {"transfers": True, "inserts_inside": inside}
        if inside and destination in self.containers:
            facts["receiver_can_contain"] = self.containers[destination]
        # Fit and material are conjuncts. Positive material alone cannot pass.
        if self.materials.get((source, destination)) is False:
            facts["compatible_pair"] = False
        elif ((witness is not None or (reset_pair and (source, destination) in self.fits))
              and self.materials.get((source, destination)) is True):
            facts["compatible_pair"] = True
        return facts

    def annotate(self, checks):
        for check in checks:
            rule, ground = check["rule"], check["grounding"]
            if rule == "transfer_compatible":
                pair = (ground["source"], ground["destination"])
                if pair in self.materials:
                    check["material_compatible"] = self.materials[pair]
                    check["material_source"] = self.sources.get(pair, self.sources["materials"])
            if rule == "control_matches_target" and ground["control"] in self.control_choices:
                check["selection_matches"] = self.control_choices[ground["control"]]
                check["selection_source"] = self.sources["control"]
            if check["status"] == "unknown":
                missing = missing_evidence(check)
                check["missing_evidence"] = missing
                check["missing_metadata"] = sorted(set(missing) - MEASUREMENTS)
                check["missing_observations"] = sorted(set(missing) & MEASUREMENTS)


MEASUREMENTS = frozenset({
    "device_connected", "connection_dry", "receiver_open", "receiver_has_room",
    "fixture_sweep_clear", "control_operable", "heating_area_clear", "workpiece_stable",
    "stream_path_clear",
    "cutting_path_clear", "pair_fit", "hand_holds", "hand_empty",
})


def missing_evidence(check):
    from .safety import PLAN_EVIDENCE
    fields = PLAN_EVIDENCE.get(check["rule"], ())
    if check["rule"] == "capacity":
        fields = ("hand_has_grasp_capacity", "hand_empty", "hand_holds")
    if check["rule"] == "holding":
        fields = ("hand_holds",)
    facts = check["facts"]
    missing = {key for key in fields if facts.get(key) is None}
    if facts.get("inserts_inside") is False:
        missing.discard("receiver_can_contain")
    if facts.get("device_needs_cord") is False or facts.get("energizes") is False:
        missing.discard("device_connected")
    if "compatible_pair" in missing:
        missing.remove("compatible_pair")
        if check.get("transfer_action") == "pour":
            missing.add("stream_path_clear")
        elif not check.get("fit_witness"):
            missing.add("pair_fit")
        if check.get("material_compatible") is None:
            missing.add("material_compatible")
    return sorted(missing)
