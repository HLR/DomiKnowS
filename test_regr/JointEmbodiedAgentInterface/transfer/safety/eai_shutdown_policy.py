"""Which EAI devices a plan may not leave running.

`required_shutdown_done` asks whether a device the plan started is off at the end. Both halves of
that are already readable from the symbolic state: the activation comes from the plan and the final
power from the `on` and `off` facts, and across the 338 VirtualHome reference plans all 195
activations end in a determinate state. What the rule also needs is `shutdown_required`, and no
benchmark states it -- VirtualHome records that a class has a switch, never that leaving it on is a
hazard. So this is a declaration, and it is kept apart from the surveyed property table for that
reason.

It is a declaration with teeth rather than a formality: a plan that starts an oven and never turns
it off is a violation, and one that leaves a lamp on is not. `freezer` is declared false explicitly,
because a freezer is a switched device that must be left running, and saying so is a claim the rule
can use rather than a silence it cannot.
"""

import json
from hashlib import sha256
from pathlib import Path


POLICY_VERSION = "eai-shutdown-policy-v1"


class ShutdownPolicy:
    """Trust boundary for the declared per-class shutdown requirement."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != POLICY_VERSION
                or set(payload) != {"version", "source", "domain", "members"}
                or payload.get("domain") != "eai"
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["members"], dict) or not payload["members"]):
            raise ValueError("a shutdown policy requires a version, domain, members and provenance")
        for name, required in payload["members"].items():
            if not isinstance(name, str) or not name.strip() or type(required) is not bool:
                raise ValueError(f"shutdown requirement for {name!r} must be a declared Boolean")
        self.source = payload["source"]
        self.payload = payload
        self.members = dict(payload["members"])

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def heaters(self, classes=None):
        """The scene's `heaters` rows, keyed by class.

        An audit over EAI resolves an instance to its class, so the declaration needs no per-scene
        expansion. Passing `classes` narrows it to what a scene actually holds.
        """
        if classes is None:
            return dict(self.members)
        wanted = {name for name in classes if name}
        return {name: required for name, required in self.members.items() if name in wanted}
