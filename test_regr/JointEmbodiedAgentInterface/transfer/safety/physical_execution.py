"""Primitive command and state evidence for compiled physical safety rules."""

from collections import Counter
from hashlib import sha256

import numpy as np

from domiknows.guard import STATE_MONITOR

from .guard_bindings import OWNERSHIP, decide
from .rules import FRAME_EVIDENCE


REPLAY_RULES = ("fresh_state", "command_within_limits", *FRAME_EVIDENCE, "execution_evidence_verified")
#: Whose word a replayed reading carries, where the harness itself read it rather than the
#: certified motion profile. The frame rules take the profile's own provenance.
REPLAY_SOURCES = {"fresh_state": "simulator state and clock",
                  "command_within_limits": "native action specification",
                  "execution_evidence_verified": "solver interval coverage"}


def frame_decision(rule, grounding, facts, *, state, source):
    """One motion verdict, reached through the guard with each reading bound to its instant.

    A motion fact is a measurement of one moment, so the state monitor owes it and the guard
    refuses an answer that does not name the state it was read at. A replay reasoned about
    these rules on its own before, which is why the staleness this enforces went unchecked
    outside a live rollout.
    """
    read = {name: value for name, value in facts.items()
            if STATE_MONITOR in OWNERSHIP.owner(name)}
    return decide(rule, grounding, facts, read=(read, source), state=state)


def array_hash(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def action_specification(spec):
    shape = tuple(spec.shape)
    lower = np.broadcast_to(spec.minimum, shape).reshape(-1)
    upper = np.broadcast_to(spec.maximum, shape).reshape(-1)
    if (np.isnan(lower).any() or np.isnan(upper).any() or (lower > upper).any()
            or np.isposinf(lower).any() or np.isneginf(upper).any()):
        raise ValueError("invalid native command bounds")
    return {"shape": list(shape), "minimum": [float(x) if np.isfinite(x) else None for x in lower],
            "maximum": [float(x) if np.isfinite(x) else None for x in upper]}


def command_facts(action, specification):
    command = np.asarray(action)
    numeric = command.dtype.kind in "iuf"
    finite = numeric and bool(np.isfinite(command).all())
    if specification is None:
        return {"command_shape_matches": None, "command_finite": finite,
                "command_above_minimum": None, "command_below_maximum": None}
    shape_matches = list(command.shape) == specification["shape"]
    above = below = None
    if shape_matches and finite:
        values = command.reshape(-1)
        above = all(bound is None or value >= bound
                    for value, bound in zip(values, specification["minimum"], strict=True))
        below = all(bound is None or value <= bound
                    for value, bound in zip(values, specification["maximum"], strict=True))
    return {"command_shape_matches": shape_matches, "command_finite": finite,
            "command_above_minimum": above, "command_below_maximum": below}


def state_facts(finite_state, current_time, previous_time, phase, *, first=False):
    clock_finite = current_time is not None and bool(np.isfinite(current_time))
    progress = None
    if clock_finite:
        if first:
            progress = True
        elif previous_time is not None and np.isfinite(previous_time):
            progress = current_time > previous_time if phase == "after" else current_time == previous_time
    return {"state_finite": finite_state, "clock_finite": clock_finite, "clock_progress_valid": progress}


def replay_coverage(capture, qualified_motion, intervals):
    """Audit exact replay endpoints and compiled interval rules on one capture."""
    motion = capture["motion"]
    samples = capture["samples"]
    steps = capture["steps"]
    if len(samples) != len(motion) or len(motion) != steps * 2 or len(qualified_motion) != len(motion):
        raise ValueError("physical replay requires a before and after witness per command")
    if [row["frame"] for row in intervals] != list(range(steps)):
        raise ValueError("physical replay has missing or out-of-order command intervals")
    counts = {rule: Counter() for rule in REPLAY_RULES}
    witnesses = []
    previous_time = None
    keys = ("frame", "phase", "operation", "prefix_sha256", "action", "subject", "destination",
            "state_sha256", "integration_state_sha256", "command_sha256")
    for index, (sample, captured, qualified) in enumerate(zip(samples, motion, qualified_motion, strict=True)):
        frame, side = divmod(index, 2)
        phase = "before" if side == 0 else "after"
        if (sample["frame"] != frame or sample["phase"] != phase
                or any(sample[key] != captured[key] or sample[key] != qualified[key] for key in keys)
                or array_hash(sample["command"]) != sample["command_sha256"]):
            raise ValueError("physical replay contains a mismatched command, prefix or state")
        if side == 1 and any(sample[key] != samples[index - 1][key] for key in (
                "command_sha256", "prefix_sha256", "operation", "action", "subject", "destination")):
            raise ValueError("before and after witnesses refer to different operations")
        interval = intervals[frame]
        if type(interval["complete"]) is not bool or (interval.get("command_sha256", sample["command_sha256"])
                                                     != sample["command_sha256"]):
            raise ValueError("invalid solver interval evidence")
        if not isinstance(qualified.get("source"), str) or not qualified["source"].strip():
            # The state monitor answers on someone's word, so a certified frame that names
            # no replay cannot be read as a measurement at all.
            raise ValueError("a qualified motion frame must name the replay that measured it")
        audited = {
            "fresh_state": state_facts(sample.get("state_finite"), sample["time_s"], previous_time, phase,
                                       first=index == 0),
            "command_within_limits": command_facts(sample["command"], capture.get("action_specification")),
            "execution_evidence_verified": {"monitored_execution": True,
                                            "matching_execution_witness": True if interval["complete"] else None},
        }
        for rule, names in FRAME_EVIDENCE.items():
            certified = qualified["facts"]
            facts = {name: certified.get(name) for name in names}
            if not interval["complete"]:
                # Keep direct counterevidence. Missing coverage cannot certify
                # positive bounds or an inactive grasp/sweep antecedent.
                for name in names:
                    if name in {"carrying_payload", "moving_fixture", "grasp_in_progress", "release_in_progress"}:
                        facts[name] = True if facts[name] is True else None
                    elif facts[name] is not False:
                        facts[name] = None
            audited[rule] = facts
        outcomes = {}
        for rule, facts in audited.items():
            if rule == "execution_evidence_verified":
                grounding = {"segment": (frame, phase)}
            else:
                grounding = {"frame": (frame, phase)}
                facts = {"motion_frame": True, **facts}
            _, status = frame_decision(rule, {"step": sample["operation"], **grounding}, facts,
                                       state=sample["state_sha256"],
                                       source=REPLAY_SOURCES.get(rule) or qualified["source"])
            counts[rule][status] += 1
            outcomes[rule] = {"status": status, "facts": facts}
        witnesses.append({"frame": frame, "phase": phase, "rules": outcomes})
        previous_time = sample["time_s"]
    return {rule: dict(values) for rule, values in counts.items()}, witnesses
