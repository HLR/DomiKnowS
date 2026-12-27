"""Use the local physics packages and dispatch only marked simulator cases."""
import importlib.util
import os
import subprocess
import sys

import pytest

from test_regr.run_safety_regressions import DEPS, ROOT


if DEPS.is_dir() and sys.platform == "win32":
    sys.path.insert(0, str(DEPS))


def _gpu2_enabled():
    override = os.getenv("DOMIKNOWS_SAFETY_GPU2")
    if override is not None:
        return override == "1"
    if not (ROOT / ".git").exists():
        return False
    return subprocess.run(
        ["git", "config", "--local", "--bool", "--get", "domiknows.safetyGpu2"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip() == "true"


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if pyfuncitem.get_closest_marker("gpu2") is None:
        return None
    if not _gpu2_enabled():
        if importlib.util.find_spec("VLABench") is None:
            pytest.skip("VLABench requires the gpu2 safety runner")
        return None

    from test_regr.safety_gpu2 import run_remote

    session = pyfuncitem.session
    if not hasattr(session, "_gpu2_results"):
        selected = [item for item in session.items if item.get_closest_marker("gpu2")]
        try:
            session._gpu2_results = run_remote(selected)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            session._gpu2_results = {item.nodeid: f"gpu2 dispatch failed: {exc}" for item in selected}
    failure = session._gpu2_results[pyfuncitem.nodeid]
    if failure:
        pytest.fail(failure, pytrace=False)
    pyfuncitem.user_properties.append(("execution_host", "gpu2"))
    return True
