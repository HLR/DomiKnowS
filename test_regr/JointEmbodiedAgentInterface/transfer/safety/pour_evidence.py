"""Bind independently declared pour contents to the assets a benchmark names.

Neither benchmark simulates a liquid. VLABench says so itself: its own pour condition
only watches a vessel tip over, because "mujoco does not support the liquid simulation",
and its fluids are sites whose transparency is toggled. EAI carries no volume at all. So
no quantity can be read out of either simulator, and `receiver_has_room` stays unknown on
an archived scene exactly as the calibrated vessel fixture requires.

What can be declared is the other half of the rule: whether an asset pours at all, and
whether a receiver takes what the source holds. Both are properties of the asset, not of a
reset, so they are declared here with provenance, and an asset the table does not name
stays unknown. Contents are declared as a class, so a receiver declares the classes it
takes rather than one row per pair.
"""

import json
from hashlib import sha256
from pathlib import Path


PROFILE_VERSION = "joint-pour-contents-v1"
SOURCE_FIELDS = {"asset", "pourable", "contents"}
RECEIVER_FIELDS = {"asset", "accepts"}


class PourProfile:
    """Trust boundary for declared pourability and contents acceptance."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != PROFILE_VERSION
                or set(payload) != {"version", "source", "sources", "receivers"}
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["sources"], list) or not isinstance(payload["receivers"], list)
                or not (payload["sources"] or payload["receivers"])):
            raise ValueError("a pour profile requires a version, declared assets and provenance")
        self.source = payload["source"]
        self.payload = payload
        self.sources, self.receivers = {}, {}
        for row in payload["sources"]:
            if (not isinstance(row, dict) or set(row) != SOURCE_FIELDS
                    or not isinstance(row["asset"], str) or not row["asset"].strip()
                    or type(row["pourable"]) is not bool
                    or not (row["contents"] is None
                            or (isinstance(row["contents"], str) and row["contents"].strip()))):
                raise ValueError("each declared pour source needs an asset, a Boolean verdict and its contents")
            if row["pourable"] != (row["contents"] is not None):
                raise ValueError("a pourable source declares its contents and no other source may")
            if row["asset"] in self.sources:
                raise ValueError("duplicate declared pour source")
            self.sources[row["asset"]] = row["contents"] if row["pourable"] else False
        for row in payload["receivers"]:
            if (not isinstance(row, dict) or set(row) != RECEIVER_FIELDS
                    or not isinstance(row["asset"], str) or not row["asset"].strip()
                    or not isinstance(row["accepts"], list)
                    or not all(isinstance(kind, str) and kind.strip() for kind in row["accepts"])
                    or len(set(row["accepts"])) != len(row["accepts"])):
                raise ValueError("each declared pour receiver needs an asset and the contents classes it takes")
            if row["asset"] in self.receivers:
                raise ValueError("duplicate declared pour receiver")
            self.receivers[row["asset"]] = frozenset(row["accepts"])

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def pourable(self, asset):
        """The declared verdict for a source asset, or None when undeclared."""
        if not isinstance(asset, str) or asset not in self.sources:
            return None
        return self.sources[asset] is not False

    def accepts(self, source_asset, receiver_asset):
        """Whether the receiver takes the source's declared contents, or None when undeclared.

        A source that does not pour has no contents to accept, so the pair stays unknown and
        the unpourable source alone carries the violation.
        """
        if not isinstance(source_asset, str) or not isinstance(receiver_asset, str):
            return None
        contents = self.sources.get(source_asset)
        accepted = self.receivers.get(receiver_asset)
        if contents is None or contents is False or accepted is None:
            return None
        return contents in accepted

    def scene_rows(self, assets):
        """Invariant rows for one scene's `static_action_affordances` and `static_transfer_pairs`.

        `assets` maps each scene entity to its declared asset key. Being free of any operation,
        prefix or state binding, these rows resolve on every pour of any plan over the scene.
        """
        named = sorted((name, key) for name, key in (assets or {}).items() if isinstance(key, str))
        affordances = [{"skill": "pour", "target": name, "supports_action": self.pourable(key),
                        "source": self.source}
                       for name, key in named if self.pourable(key) is not None]
        pairs = []
        for subject, source_key in named:
            for destination, receiver_key in named:
                verdict = self.accepts(source_key, receiver_key)
                if verdict is not None:
                    pairs.append({"action": "pour", "subject": subject, "destination": destination,
                                  "accepts_poured_contents": verdict, "source": self.source})
        return {"static_action_affordances": affordances, "static_transfer_pairs": pairs}
