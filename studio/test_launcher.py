import subprocess
from unittest.mock import Mock

import pytest

from studio import run


def test_ui_rebuilds_only_what_changed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ui = run.UI
    (ui / "node_modules").mkdir(parents=True)
    (ui / "dist").mkdir()
    for name in (
        "package.json",
        "package-lock.json",
        "app.tsx",
        "logic.ts",
        "app.css",
        "index.html",
    ):
        (ui / name).touch()
    for name in ("world.json", "rdfsharp.json"):
        (ui.parents[1] / name).touch()
    for name in ("app.js", "preview.js", "app.css", "lasso.css", "index.html"):
        (ui / "dist" / name).touch()
    monkeypatch.setattr(run.shutil, "which", lambda name: "npm")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append(cmd[1]))
    run.prepare_ui(False)
    run.prepare_ui(False)
    assert calls == ["ci", "run"]
    (ui / "logic.ts").write_text("changed")
    run.prepare_ui(False)
    assert calls[-1:] == ["run"] and len(calls) == 3
    (ui / "package-lock.json").write_text("changed")
    run.prepare_ui(False)
    assert calls[3:] == ["ci", "run"]
    (ui / "dist/lasso.css").unlink()
    run.prepare_ui(False)
    assert calls[5:] == ["run"]


def test_failed_install_retries_without_replacing_existing_project(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    run.STUDIO.mkdir(parents=True)
    run.REQUIREMENTS.touch()
    (tmp_path / "pyproject.toml").touch()
    env = tmp_path / "existing"
    py = env / run.PYTHON
    py.parent.mkdir(parents=True)
    py.touch()
    (env / "pyvenv.cfg").touch()
    ok = subprocess.CompletedProcess([], 0)
    invoke = Mock(side_effect=[ok, subprocess.CalledProcessError(1, "pip"), ok, ok])
    monkeypatch.setattr(subprocess, "run", invoke)
    with pytest.raises(subprocess.CalledProcessError):
        run.prepare_python(env, False)
    assert run.prepare_python(env, False) == py
    assert run.prepare_python(env, False) == py
    assert invoke.call_count == 4
    assert "-e" not in invoke.call_args.args[0]
