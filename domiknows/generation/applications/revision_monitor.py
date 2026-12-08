"""Semantic compilation of grounded actions under a pinned ruleset."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Callable

from ..grounded_facts import FactState
from ..rule_revision import GroundedAction, RuleSet
from .planning_monitor import STEP_CONTRACT_FIELDS, canonical, step_contract_digest


def _check_ordinary_rules(snapshot):
    extensions = snapshot.extensions
    if extensions is not None and (extensions.predicates or extensions.skills or extensions.tasks):
        raise ValueError("revision monitoring requires ordinary action rules")


def snapshot_document(snapshot):
    """Serialize the ordinary ruleset so a deployment can retain and reload it."""
    _check_ordinary_rules(snapshot)
    return {
        "version": snapshot.version,
        "domain": asdict(snapshot.domain),
        "rules": [asdict(rule) for rule in snapshot.rules],
        "protected": sorted(snapshot.extensions.protected_ids) if snapshot.extensions else [],
    }


@dataclass(frozen=True)
class SingleActionRevisionProfile:
    """The trusted profile derives the action from the executive's bound step."""

    snapshot: RuleSet
    ground: Callable[[dict], GroundedAction]

    def __post_init__(self):
        _check_ordinary_rules(self.snapshot)

    def identity(self):
        definition = snapshot_document(self.snapshot)
        version = definition.pop("version")
        return {"version": version, "digest": hashlib.sha256(canonical(definition).encode()).hexdigest()}

    def _check_identity(self, facts):
        identity = self.identity()
        requested = facts["ruleSnapshot"]
        if not isinstance(requested, dict) or type(requested.get("version")) is not int or requested != identity:
            raise ValueError("request names a different rule snapshot")
        return identity

    def validate(self, artifact, facts):
        identity = self._check_identity(facts)
        nodes = artifact["nodes"]
        if (artifact["scope"] != "local" or len(nodes) != 1 or artifact.get("groups")
                or artifact.get("directives") or nodes[0].get("maxAttempts", 1) != 1):
            raise ValueError("revision profile requires a single local action")
        self._check_step(facts["step"], nodes[0], self._state(facts))
        return identity

    @staticmethod
    def _state(facts):
        return FactState(frozenset(map(tuple, facts["positive"])), frozenset(map(tuple, facts["negative"])))

    def _check_step(self, step, node, state):
        if (not isinstance(step, dict) or step.get("directive")
                or any(step.get(key) != node[key] for key in ("id", "actor", "actionClass"))
                or step_contract_digest(step) != node.get("stepDigest")):
            raise ValueError("request facts are bound to a different plan step")
        bound_step = {key: step[key] for key in STEP_CONTRACT_FIELDS if key in step}
        action = self.ground(bound_step)
        if self.snapshot.applicability(action, state) is not True:
            raise ValueError("the pinned ruleset cannot establish the action preconditions")
        return action


class SequentialRevisionProfile(SingleActionRevisionProfile):
    """Validate a serial local plan by applying each modeled transition in order."""

    def validate(self, artifact, facts):
        identity = self._check_identity(facts)
        nodes = {node["id"]: node for node in artifact["nodes"]}
        steps = facts["steps"]
        if (artifact["scope"] != "local" or not nodes or artifact.get("groups") or artifact.get("directives")
                or not isinstance(steps, list) or len(steps) != len(nodes)):
            raise ValueError("revision profile requires a nonempty serial local plan")
        state = self._state(facts)
        previous = []
        for step in steps:
            node = nodes.pop(step["id"], None)
            if (node is None or node["dependsOn"] != previous or node["dependsOnDirectives"]
                    or node["maxAttempts"] != 1):
                raise ValueError("revision steps do not match the serial monitor order")
            action = self._check_step(step, node, state)
            resolution = self.snapshot.resolve_effects(action, state)
            if resolution.conflicts:
                raise ValueError(f"unresolved effects for step {step['id']}")
            state = FactState(state.positive - resolution.unknown, state.negative - resolution.unknown)
            state = state.update(resolution.writes.positive, resolution.writes.negative)
            previous = [node["id"]]
        return identity
