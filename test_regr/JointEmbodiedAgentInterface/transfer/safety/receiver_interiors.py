"""Declared candidate points inside a receiver whose asset states no interior of its own.

A container that authors an `int_*` frame says where its cavity is, and the capture reads it. The
rest say nothing, and for those this is the trust boundary: a reviewed declaration, per asset class,
of **where to look** inside the receiver, as fractions of the box its own key sites span. It states
no extent and no clearance. Everything about the room itself is still measured at that point, with
the receiver's own geometry counted as obstacle, so a declaration here can only direct the probe --
it cannot assert that anything fits, and a point the scene refutes stays refuted.

That division is deliberate. A declared cavity size would be a number nobody measured standing in
for geometry; a declared anchor is a claim about the asset's shape that the probe then tests, and
an anchor in the wrong place shows up as an obstacle rather than as a false pass.
"""

import json
from hashlib import sha256
from pathlib import Path


PROFILE_VERSION = "joint-receiver-interiors-v1"
FIELDS = {"asset_class", "anchor_fraction_xyz", "review"}


class InteriorProfile:
    """Trust boundary for declared interior anchors."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != PROFILE_VERSION
                or set(payload) != {"version", "source", "anchors", "refused"}
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["anchors"], list) or not payload["anchors"]
                or not isinstance(payload["refused"], list)):
            raise ValueError("an interior profile requires a version, declared anchors, the classes"
                             " it refuses and provenance")
        self.source = payload["source"]
        self.payload = payload
        self.anchors = {}
        for row in payload["anchors"]:
            if (not isinstance(row, dict) or set(row) != FIELDS
                    or not isinstance(row["asset_class"], str) or not row["asset_class"].strip()
                    or not isinstance(row["review"], str) or not row["review"].strip()):
                raise ValueError("each declared anchor needs an asset class, a fraction and a review")
            fraction = row["anchor_fraction_xyz"]
            if (not isinstance(fraction, list) or len(fraction) != 3
                    or not all(type(value) is float and 0.0 <= value <= 1.0 for value in fraction)):
                raise ValueError("an anchor is three fractions of the authored box, each in [0, 1]")
            if row["asset_class"] in self.anchors:
                raise ValueError("duplicate declared anchor")
            self.anchors[row["asset_class"]] = tuple(fraction)
        self.refused = {}
        for row in payload["refused"]:
            if (not isinstance(row, dict) or set(row) != {"asset_class", "reason"}
                    or not all(isinstance(row[key], str) and row[key].strip() for key in row)):
                raise ValueError("each refusal needs an asset class and the reason it is refused")
            if row["asset_class"] in self.refused or row["asset_class"] in self.anchors:
                raise ValueError("a class is either declared or refused, not both")
            self.refused[row["asset_class"]] = row["reason"]

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw.decode("utf-8"))), sha256(raw).hexdigest()

    def anchor(self, asset_class):
        """The declared fractions for this class, or None where nothing is declared."""
        return self.anchors.get(asset_class)
