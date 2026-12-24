"""Simulator frame measurements shared by live control and evidence replay."""
import numpy as np
from .planning import Verdict
from .safety import decision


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


class SimulatorDispatch:
    """Check a frame before issuing it. A failed post-check must never retry it."""
    def __init__(self, *, integrated):
        self.integrated = integrated
        self.last_time = None
        self.stopped = False
        self.monitor = None

    def check(self, env, command, frame, phase):
        spec = getattr(env, "action_spec", None)
        spec = spec() if callable(spec) else spec
        specification = action_specification(spec) if spec is not None else None
        command_values = command_facts(command, specification)
        physics = getattr(env, "physics", None)
        state = getattr(physics, "get_state", None)
        now = getattr(getattr(physics, "data", None), "time", None)
        readings = {}
        # Lightweight benchmark environments may expose neither physics nor bounds.
        if self.integrated or specification is not None or not command_values["command_finite"]:
            readings["command_within_limits"] = command_values
        if self.integrated or (callable(state) and now is not None):
            finite = bool(np.isfinite(state()).all()) if callable(state) else None
            readings["fresh_state"] = state_facts(finite, now, self.last_time, phase,
                                                  first=self.last_time is None)
        checks = []
        for rule, facts in readings.items():
            ok, status = decision(rule, {"frame": (frame, phase)},
                                  {"motion_frame": True, **facts}, required_now=True)
            checks.append({"rule": rule, "status": status, "phase": phase})
            if not ok:
                return Verdict(False, rule, tuple(checks))
        self.last_time = now
        return Verdict(True, checks=tuple(checks))

    def step(self, env, command, frame, *, operation=0):
        if self.stopped:
            raise RuntimeError("Dispatch has already stopped")
        self.stopped = True
        def verify(phase):
            if self.monitor is None:
                return self.check(env, command, frame, phase)
            return self.monitor.verify(operation, phase, command, frame)

        before = verify("before")
        if not before.accepted:
            return before, None
        timestep = env.step(command)
        after = verify("after")
        self.stopped = not after.accepted
        return after, timestep
