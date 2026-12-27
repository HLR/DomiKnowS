import __main__
from argparse import Namespace
from pathlib import Path

import pytest

from domiknows import utils
from test_regr import embodied_runtime as runtime


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    tests = root / "test_regr"
    tests.mkdir(parents=True)
    monkeypatch.setattr(runtime, "__file__", str(tests / "embodied_runtime.py"))
    monkeypatch.setattr(utils, "__file__", str(root / "domiknows" / "utils.py"))
    monkeypatch.chdir(root)
    return root


def test_replay_output_paths(checkout, tmp_path):
    runs = checkout / "test_regr/runs"
    for path in ("replay_trial/a.jsonl", "runs/replay_trial/a.jsonl",
                 checkout / "replay_trial/a.jsonl", runs / "replay_trial/a.jsonl"):
        assert runtime.run_output(path) == runs / "replay_trial/a.jsonl"
    assert runtime.run_output("result.jsonl") == runs / "result.jsonl"
    assert runtime.run_output(tmp_path / "external") == tmp_path / "external"


@pytest.mark.parametrize("command", ["train-agent", "train-controller", "train-planner", "diagnose-controller"])
def test_run_directory(checkout, command):
    args = Namespace(command=command, output="horizonless_run")
    runtime.configure(args, [])
    assert Path(args.output) == checkout / "test_regr/runs/horizonless_run"


def test_root_logging_and_worker_override(checkout, monkeypatch):
    monkeypatch.delenv("DOMIKNOWS_LOG_DIR", raising=False)
    for script in (None, checkout / "runner.py"):
        monkeypatch.setattr(__main__, "__file__", script, raising=False)
        assert Path(utils._default_log_dir()) == checkout / "test_regr/runs/logs"
    monkeypatch.setenv("DOMIKNOWS_LOG_DIR", "worker-1")
    assert utils._default_log_dir() == "worker-1"
