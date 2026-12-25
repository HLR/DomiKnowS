"""Bind measured flask contact to an explicit native or counterfactual surface.

The compiled contact proves which geometry was touched. Only the separate
coated variant has a declared wetted surface. No chemical reaction is modeled.
"""

import json

from domiknows.embodiedAgent.native_assets import component_key

from .receiver_contact import FLASK, PROFILE, contact, validate_contact

# Allowlisted exports from the paired contact capture and original calibrated
# fixture. A new measurement campaign needs its own review before use.
CAPTURE = "cef9c8d66bf310aeb952278bbd336821f23d7e5c8e1067aab0fd716c29649169"
INSTRUMENTS = "bda33bd99dc75aea809234417454ab7d38ac1c2224cf9d7e6a92bb49c0ac21e8"


class ReceiverProbe:
    def __init__(self, path, instruments, variant):
        if variant not in ("stock", "coated"):
            raise ValueError("Choose stock or coated explicitly")
        batch = json.loads(path.read_text(encoding="utf8"))
        if component_key(batch) != CAPTURE or component_key(instruments) != INSTRUMENTS:
            raise ValueError("Unreviewed contact batch or instrument archive")
        self.variant = variant
        self.poses = batch["poses"]
        self.control = batch["stock"]["trials"]
        self.trials = batch[variant]["trials"]
        self.spec = batch[variant]["spec_sha256"]
        self.surface = batch[variant]["text"]
        self.readings = {k: component_key(instruments[k]) for k in self.poses}
        self.seen = set()

    def bind(self, key, scene, instrument):
        if key in self.seen or key not in self.readings or component_key(instrument) != self.readings[key]:
            raise ValueError("Duplicate or mismatched native reading")
        reset = component_key({"components": scene["components"], "room": scene.get("scene")})
        if reset != instrument["scene_sha256"]:
            raise ValueError("Contact belongs to another reset")
        (flask,) = [c for c in scene["components"] if c["name"] == "flask"]
        if (
            flask["xml_path"] != FLASK
            or flask["class"] != "CommonContainer"
            or self.poses[key] != {k: flask[k] for k in ("position", "orientation")}
        ):
            raise ValueError("Receiver geometry or pose changed")
        baseline, trial = self.control[key], self.trials[key]
        if (
            not trial["hits"]
            or trial["step"] is None
            or trial["step"] <= 0
            or {**trial, "hits": [dict(hit, tag=None) for hit in trial["hits"]]} != baseline
        ):
            raise ValueError("Missing or different contact in paired control")
        audit = {
            "variant": self.variant,
            "capture": CAPTURE,
            "model": self.spec,
            "scene": reset,
            "trial": component_key(trial),
            "surface": self.surface or None,
            "prefixes": [p["prefix_sha256"] for p in instrument["pours"]],
        }
        output = instrument
        if self.variant == "coated":
            if self.surface != "modeled-PFA" or any(h["tag"] != 1 for h in trial["hits"]):
                raise ValueError("No matching coating on the contacted surface")
            output = contact(scene, instrument, profile=PROFILE)
            validate_contact(scene, output)
        self.seen.add(key)
        return output, audit

    def check_complete(self):
        if self.seen != self.poses.keys():
            raise ValueError("Not every measured reset was replayed")
