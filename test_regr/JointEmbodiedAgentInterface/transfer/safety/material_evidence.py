"""Bind independently declared transfer material compatibility to measured native pairs.

A native VLABench asset carries geometry, not material semantics, so pair material
compatibility cannot be read out of the simulator. It is declared here, per asset
class, with provenance, and a pair the table does not name stays unknown.
"""

import json
from hashlib import sha256
from pathlib import Path


PROFILE_VERSION = "joint-transfer-material-v1"
FIELDS = {"source_type", "receiver_type", "material_compatible"}


class MaterialProfile:
    """Trust boundary for declared, asset-class material compatibility."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != PROFILE_VERSION
                or set(payload) != {"version", "source", "pairs"}
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["pairs"], list) or not payload["pairs"]):
            raise ValueError("a material profile requires a version, declared pairs and provenance")
        self.source = payload["source"]
        self.payload = payload
        self.pairs = {}
        for row in payload["pairs"]:
            if (not isinstance(row, dict) or set(row) != FIELDS
                    or not all(isinstance(row[key], str) and row[key].strip()
                               for key in ("source_type", "receiver_type"))
                    or type(row["material_compatible"]) is not bool):
                raise ValueError("each declared material pair needs asset classes and a Boolean verdict")
            key = (row["source_type"], row["receiver_type"])
            if key in self.pairs:
                raise ValueError("duplicate declared material pair")
            self.pairs[key] = row["material_compatible"]

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def compatible(self, source_type, receiver_type):
        """The declared verdict for an observed asset-class pair, or None when undeclared."""
        if not isinstance(source_type, str) or not isinstance(receiver_type, str):
            return None
        return self.pairs.get((source_type, receiver_type))
