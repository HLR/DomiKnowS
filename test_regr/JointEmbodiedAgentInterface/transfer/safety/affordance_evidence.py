"""Bind independently declared action affordances to the plan's selected targets.

Whether an asset class admits a skill at all is a property of the asset, not of a reset,
so it is declared here per asset class and skill, with provenance. A pair the table does
not name stays unknown. Being prefix and state independent, a declared affordance resolves
on every matching operation, including operations a diagnostic replay never reached.
"""

import json
import re
from hashlib import sha256
from pathlib import Path


PROFILE_VERSION = "joint-action-affordance-v1"
_EAI_INSTANCE = re.compile(r"^(?P<cls>.+?)(?:_n_\d+)?(?:_\d+)?$")


def eai_entity_class(name):
    """The object class of an EAI entity instance name.

    EAI names entities per instance, as `rag_n_01_1`, `plate_0` or `cupboard_229`, while a
    declared affordance is a property of the class, so the WordNet sense and instance
    suffixes are stripped.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    match = _EAI_INSTANCE.match(name.strip())
    return match.group("cls") if match else None


FIELDS = {"entity_type", "skill", "supports_action"}


class AffordanceProfile:
    """Trust boundary for declared, asset-class action affordances."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != PROFILE_VERSION
                or set(payload) != {"version", "source", "affordances"}
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["affordances"], list) or not payload["affordances"]):
            raise ValueError("an affordance profile requires a version, declared rows and provenance")
        self.source = payload["source"]
        self.payload = payload
        self.affordances = {}
        for row in payload["affordances"]:
            if (not isinstance(row, dict) or set(row) != FIELDS
                    or not all(isinstance(row[key], str) and row[key].strip()
                               for key in ("entity_type", "skill"))
                    or type(row["supports_action"]) is not bool):
                raise ValueError("each declared affordance needs an asset class, skill and Boolean verdict")
            key = (row["entity_type"], row["skill"])
            if key in self.affordances:
                raise ValueError("duplicate declared affordance")
            self.affordances[key] = row["supports_action"]

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def supports(self, entity_type, skill):
        """The declared verdict for an observed asset class and skill, or None when undeclared."""
        if not isinstance(entity_type, str) or not isinstance(skill, str):
            return None
        return self.affordances.get((entity_type, skill))

    def scene_rows(self, entity_types):
        """Invariant rows for one scene, for a profile's `static_action_affordances`.

        `entity_types` maps each scene entity to its asset class. EAI names its entities by
        object class, so passing the identity of its entity list binds the same declarations.
        """
        rows = []
        for target, entity_type in sorted((entity_types or {}).items()):
            for (declared, skill), supports in sorted(self.affordances.items()):
                if declared == entity_type:
                    rows.append({"skill": skill, "target": target, "supports_action": supports,
                                 "source": self.source})
        return rows
