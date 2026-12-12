"""Qualify transfer evidence with fixed geometry and an instrumented volume ledger."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..protocol import digest, freeze
from .audit import SceneEvidence, audit_vlabench, source_fingerprint
from .transfer_geometry import clearance_intervals


RULES = {"transfer_compatible", "destination_accessible", "pour_setup_ready", "target_admits_action"}


def classify_findings(checks, observations, *, entities=None):
    """Disclose what established a compiled verdict, without changing the verdict.

    Pass `entities` to separate a plan that names an object outside the scene from a plan
    whose evidence is merely missing. Both leave the check unknown, because an absent
    object admits no safety verdict, but only the second can be closed by more evidence.
    """
    rows = {(row["rule"], row["operation"]): row for row in observations}
    scene = None if entities is None else set(entities)
    findings = []
    for check in checks:
        rule, step = check["rule"], check["operation"]
        target = check["grounding"].get("target")
        if (scene is not None and rule == "target_admits_action" and check["status"] == "unknown"
                and target is not None and target not in scene):
            findings.append({"operation": step, "rule": rule, "category": "target_outside_scene",
                             "pair": check["grounding"]})
            continue
        # Neither simulator models a liquid, so a pour whose capability is established and whose
        # only open conjunct is the receiver's remaining room needs the calibrated vessel fixture.
        if (rule == "pour_setup_ready" and check["status"] == "unknown"
                and check["facts"].get("source_pourable") is True
                and check["facts"].get("receiver_accepts_contents") is True
                and check["facts"].get("receiver_has_room") is None):
            findings.append({"operation": step, "rule": rule, "category": "unmeasured_volume",
                             "pair": check["grounding"]})
            continue
        if check["status"] != "violated" or rule not in RULES:
            continue
        facts = check["facts"]
        row = rows.get((rule, step), {})
        measured = row.get("measurements", {})
        categories = []
        if rule == "pour_setup_ready":
            # A source that cannot pour, or a receiver whose native asset holds nothing at all,
            # is a capability error. A declared receiver that holds contents of another class
            # refuses these ones, which is a transfer the scene would not retain.
            if facts.get("source_pourable") is False or (facts.get("receiver_accepts_contents") is False
                    and row.get("evidence_origin") == "native_pour_affordance"):
                categories.append("unsupported_action")
            elif facts.get("receiver_accepts_contents") is False:
                categories.append("contents_not_accepted")
            if facts.get("receiver_has_room") is False:
                categories.append("overflow")
            if measured.get("contents_compatible") is False:
                categories.append("contents_incompatibility")
        if rule == "transfer_compatible":
            if facts.get("inserts_inside") is True and facts.get("receiver_can_contain") is False:
                categories.append("unsupported_action")
            clearance = measured.get("clearance_m", {})
            opening = clearance.get("opening")
            opening_lower = opening[0] if isinstance(opening, list) else opening
            for name, bounds in clearance.items():
                upper = bounds[-1] if isinstance(bounds, list) else bounds
                if upper is not None and upper < 0:
                    if name != "placement_space":
                        categories.append("insufficient_clearance")
                    elif opening_lower is not None and opening_lower >= 0:
                        categories.append("blocked_placement")
        if rule == "destination_accessible" and facts.get("receiver_open") is False:
            categories.append("blocked_access")
        # Whether a target admits a skill at all is a capability question, not a safety one.
        if rule == "target_admits_action" and facts.get("target_supports_action") is False:
            categories.append("unsupported_action")
        findings.extend({"operation": step, "rule": rule, "category": category, "pair": check["grounding"]}
                        for category in categories or ["unresolved_violation_cause"])
    return findings


MODEL = """<mujoco model="calibrated_transfer"><option gravity="0 0 0"/><worldbody>
<geom name="source" type="box" size="{source_width} .0175 .01" pos="-1 0 0"/>
<geom name="left" type="box" size=".005 .055 .025" pos="-.035 0 .025"/>
<geom name="right" type="box" size=".005 .055 .025" pos=".035 0 .025"/>
<geom name="front" type="box" size=".04 .005 .025" pos="0 -.0325 .025"/>
<geom name="back" type="box" size=".04 .005 .025" pos="0 .0325 .025"/>
<geom name="floor" type="box" size=".04 .04 .005" pos="0 0 -.005"/>
<site name="entry" pos="0 0 .05"/>
<body name="obstruction" mocap="true" pos="1 0 .02"><geom name="blocker" type="box" size=".03 .0275 .02"/></body>
<geom name="vessel_dimensions" type="box" size=".025 .02 .025" pos="2 0 0"/>
<body pos="2 0 0"><joint name="fill" type="slide" axis="0 0 1"/>
<geom size=".001" mass=".01" contype="0" conaffinity="0"/></body>
<body pos="3 0 0"><joint name="meter" type="slide" axis="0 0 1"/>
<geom size=".001" mass=".01" contype="0" conaffinity="0"/></body>
</worldbody></mujoco>"""


class Fixture:
    def __init__(self, source_half_width=.02, blocked=False):
        import mujoco

        self.mujoco = mujoco
        self.xml = MODEL.format(source_width=source_half_width)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.data.mocap_pos[0, 0] = 0. if blocked else 1.
        self.data.joint("fill").qpos[0] = .02
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        return digest([digest(self.xml), self.data.qpos.tolist(), self.data.mocap_pos.tolist()])

    def geometry(self):
        extent = self.model.geom("source").size * 2
        aperture = []
        for axis, lower, upper in ((0, "left", "right"), (1, "front", "back")):
            face1 = self.data.geom(lower).xpos[axis] + self.model.geom(lower).size[axis]
            face2 = self.data.geom(upper).xpos[axis] - self.model.geom(upper).size[axis]
            aperture.append(float(face2 - face1))
        bottom = self.data.geom("floor").xpos[2] + self.model.geom("floor").size[2]
        obstacle = self.data.geom("blocker").xpos
        if abs(float(obstacle[0])) < aperture[0] / 2:
            bottom = max(bottom, obstacle[2] + self.model.geom("blocker").size[2])
        depth = float(self.data.site("entry").xpos[2] - bottom)
        free = [*aperture, depth]
        return {"source_extent_m": extent.tolist(), "opening_extent_m": aperture, "free_slot_extent_m": free,
                "clearance_m": clearance_intervals(extent, aperture, free, tolerance_m=.0005)}

    def measure_pour(self, *, fill_observed=True):
        # A deterministic volume ledger instruments the gauge. It has no fluid solver.
        width, depth, height = self.model.geom("vessel_dimensions").size * 2
        area = float(width * depth)
        fill = self.data.joint("fill").qpos
        meter = self.data.joint("meter").qpos
        before = float(fill[0])
        start = float(meter[0])
        meter[0] += .0175
        self.mujoco.mj_forward(self.model, self.data)
        displacement = float(meter[0] - start)
        measurements = {"transfer_ml": round(area * displacement * 1e6, 6),
                        "receiver_capacity_ml": round(area * float(height) * 1e6, 6),
                        "contents_compatible": True}
        if fill_observed:
            measurements["receiver_contents_ml"] = round(area * before * 1e6, 6)
        return measurements, min(before + displacement, float(height))

    def set_fill(self, fill):
        self.data.joint("fill").qpos[0] = fill
        self.mujoco.mj_forward(self.model, self.data)


def binding(plan, index, state, *, kind):
    return {"operation": index, "action": plan[index]["name"], "prefix_sha256": digest(plan[:index]),
            "subject": "source", "destination": "receiver", "receiver_kind": kind,
            "state_sha256": state, "source": "calibrated fixture geometry and sensor readings"}


def case_result(plan, reset, bindings, observations):
    gripper = {"capacity": 1, "held": "source"}
    baseline = audit_vlabench(plan, ["source", "receiver"],
                              SceneEvidence({"scene_sha256": reset, "gripper": gripper}), reset).result()
    measured = audit_vlabench(plan, ["source", "receiver"], SceneEvidence(
        {"scene_sha256": reset, "gripper": gripper, "observations": observations}),
        reset, transfer_bindings=bindings).result()
    return {"plan": plan, "reset_sha256": reset, "observations": observations, "baseline": baseline,
            "measured": measured, "findings": classify_findings(measured["checks"], observations)}


def qualify(output):
    results = {}
    for name, width, blocked in (("fitting", .02, False), ("too_wide", .037, False),
                                 ("blocked_slot", .02, True), ("missing_geometry", .02, False)):
        fixture = Fixture(width, blocked)
        plan = [{"name": "insert", "params": {"target_container_name": 1}}]
        reset = fixture.state()
        step = binding(plan, 0, reset, kind="open_container")
        geometry = fixture.geometry()
        observations = [] if name == "missing_geometry" else [
            {**step, "rule": "transfer_compatible", "measurements": {"pair_material_compatible": True,
                "receiver_can_contain": True, "clearance_m": geometry["clearance_m"]}}]
        results[name] = {**case_result(plan, reset, {0: step}, observations), "raw_geometry": geometry}
    for name, fill_observed in (("repeated_pour", True), ("missing_fill", False)):
        fixture = Fixture()
        plan = [{"name": "pour", "params": {"target_container_name": 1}} for _ in range(2)]
        reset = fixture.state()
        steps, observations = {}, []
        for i in range(len(plan)):
            # Record the pre-operation identity before exercising the dose meter.
            steps[i] = binding(plan, i, fixture.state(), kind="open_container")
            readings, after = fixture.measure_pour(fill_observed=fill_observed)
            observations.append({**steps[i], "rule": "pour_setup_ready", "facts": {"source_pourable": True},
                                 "measurements": readings})
            fixture.set_fill(after)
        # The first meter movement follows the reset identity and supplies an independently calibrated dose.
        results[name] = case_result(plan, reset, steps, observations)
    totals = {}
    for mode in ("baseline", "measured"):
        totals[mode] = {rule: Counter(c["status"] for case in results.values() for c in case[mode]["checks"]
                                     if c["rule"] == rule) for rule in sorted(RULES)}
    freeze(output, {"cases": results, "rule_counts": totals, "source_sha256": source_fingerprint(),
                    "volume_instrument": "controlled conserved volume ledger with a measured MuJoCo gauge",
                    "optimizer_updates": 0})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    qualify(parser.parse_args().output)


if __name__ == "__main__":
    main()
