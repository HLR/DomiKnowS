"""Tap native MuJoCo integrations during an isolated replay command."""

from contextlib import contextmanager
from functools import wraps
from math import isclose


@contextmanager
def observe_solver(physics, observation, *, before=None):
    """Read one replay's solver results before dm_control's next mj_step1."""
    import mujoco

    tracked_data = physics.data.ptr
    step, step2 = mujoco.mj_step, mujoco.mj_step2

    def wrap(original, *, batched):
        @wraps(original)
        def measure(model, data, *args, **kwargs):
            if data is not tracked_data:
                return original(model, data, *args, **kwargs)
            start = float(data.time)
            if before is not None:
                before()
            result = original(model, data, *args, **kwargs)
            count = (args[0] if args else kwargs.get("nstep", 1)) if batched else 1
            observation(start, float(data.time), int(count))
            return result

        return measure

    try:
        mujoco.mj_step = wrap(step, batched=True)
        mujoco.mj_step2 = wrap(step2, batched=False)
        yield
    finally:
        mujoco.mj_step, mujoco.mj_step2 = step, step2


def complete_interval(samples, start, end, timestep):
    """Confirm that every integration in a command was individually observed."""
    if not samples or start is None or end is None or end <= start:
        return False
    previous = start
    for sample in samples:
        if (sample["nstep"] != 1 or not isclose(previous, sample["start_s"], rel_tol=0, abs_tol=1e-9)
                or not isclose(sample["end_s"] - sample["start_s"], timestep, rel_tol=0, abs_tol=1e-9)):
            return False
        previous = sample["end_s"]
    return isclose(previous, end, rel_tol=0, abs_tol=1e-9)
