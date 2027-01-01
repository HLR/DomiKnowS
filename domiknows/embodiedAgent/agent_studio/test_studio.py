import time
import uuid

import pytest
from fastapi.testclient import TestClient

from . import app as studio


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "HOME", tmp_path)
    monkeypatch.setattr(studio, "DB", tmp_path / "test.db")
    with TestClient(studio.app, headers={"x-studio": "1"}) as c:
        yield c


def wait(c, uid):
    for _ in range(240):
        j = c.get("/api/v1/runs/" + uid).json()
        if j["status"] in ("failed", "completed", "cancelled", "paused"):
            assert j["status"] == "completed", j.get("tail", j)
            return j
        time.sleep(1)
    raise TimeoutError(j)


def test_lifecycle(client):
    c = client
    api = "/api/v1/runs"
    initial = {"allowed": True, "opened": False, "stored": False, "transferring": True}
    spec = {
        "yaml": c.get("/api/v1/init").json()["agents"]["cabinet"],
        "operation": "train",
        "epochs": 2,
        "samples": [{"observation": initial}],
        "request_id": str(uuid.uuid4()),
    }
    uid = c.post(api, json=spec).json()[0]
    assert c.post(api, json=spec).json() == [uid]
    j = wait(c, uid)
    assert j["finished"] >= j["started"] >= j["created"]
    stages = [event for event in j["events"] if event["kind"] == "stage"]
    assert [(e["epoch"], e["total"]) for e in stages] == [(i, 6) for i in range(6)]
    assert j["events"][-1]["epoch"] == 6
    spec.update(
        operation="batch", checkpoint=uid + "/epoch-6.pt", request_id=str(uuid.uuid4())
    )
    spec["samples"].append({"observation": dict(initial, allowed=False)})
    batch = wait(c, c.post(api, json=spec).json()[0])
    rows = batch["events"][-2:]
    assert [r["accepted"] for r in rows] == [True, False]
    assert [a["name"] for a in rows[0]["plan"]] == ["open", "insert"]
    assert c.put("/api/v1/workspace", json={"tabs": [1, 2]}).is_success
    assert c.get("/api/v1/init").json()["workspace"]["tabs"] == [1, 2]


def test_local_only(client):
    assert (
        client.put(
            "/api/v1/workspace", json={}, headers={"origin": "http://other"}
        ).status_code
        == 403
    )


def test_scheduler(client):
    j = {"spec": {"host": "local", "device": "auto", "memory": 100, "preempt": False}}
    devices = {
        "local": [{"id": 1, "free": 99, "load": 2}, {"id": 2, "free": 500, "load": 7}]
    }
    assert studio.placement(j, [], devices) == ("local", 2)
    assert studio.placement(j, [{"host": "local", "gpu": 2}], devices) is None


def test_shared_gpu_across_profiles(monkeypatch):
    hosts = {k: {"mode": "ssh", "alias": "cluster"} for k in ("a", "b")}
    monkeypatch.setattr(studio, "get", lambda *args: hosts)
    job = {"spec": {"host": "b", "device": "auto", "memory": 100, "preempt": False}}
    probes = {"b": [{"id": 1, "free": 500, "load": 0}]}
    active = [{"host": "a", "gpu": 1}]
    assert studio.placement(job, active, probes) is None
    hosts["b"]["alias"] = "other"
    assert studio.placement(job, active, probes) == ("b", 1)


def test_nvml_probe_failure_is_visible_and_unschedulable(tmp_path, monkeypatch):
    import subprocess

    from . import transport, worker

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, "nvidia-smi", output="Failed to initialize NVML: Unknown Error"
        )

    monkeypatch.setattr(worker.subprocess, "check_output", failed)
    assert transport.rpc(tmp_path, {"op": "probe"}) == []
    report = transport.rpc(tmp_path, {"op": "inspect"})
    assert report["devices"] == []
    assert "Failed to initialize NVML" in report["gpu_probe_error"]


def test_worker_service(tmp_path, monkeypatch):
    import os
    import secrets
    import socket
    import subprocess
    import sys

    from .transport import Host

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("STUDIO_TOKEN_" + str(port), secrets.token_urlsafe(32))
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path))
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "domiknows.embodiedAgent.agent_studio",
            "--worker",
            "--port",
            str(port),
        ],
        env=env,
    )
    try:
        h = Host({"mode": "worker", "port": port}, tmp_path)
        for _ in range(50):
            try:
                assert isinstance(h.call("probe"), list)
                break
            except OSError:
                time.sleep(0.2)
        uid = uuid.uuid4().hex
        f = tmp_path / "input.pt"
        f.write_bytes(b"0123456789" * 210000)
        h.upload(uid, f)
        f.write_bytes(b"wrong")
        h.fetch(uid, f)
        assert f.read_bytes() == b"0123456789" * 210000
    finally:
        p.terminate()
        p.wait(10)


def test_datasets(tmp_path):
    from .catalog import build_dataset

    d = tmp_path / "input"
    d.mkdir()
    f = d / "episode.json"
    f.write_text("{}")
    a = build_dataset(d, tmp_path / "out")
    assert a["count"] == 1
    f.write_text('{"value":true}')
    assert build_dataset(d, tmp_path / "out")["version"] != a["version"]
    (d / ".env").touch()
    with pytest.raises(ValueError):
        build_dataset(d, tmp_path / "out")


def test_permission_recovery(tmp_path, monkeypatch):
    from .worker import Path, write

    replace = Path.replace
    calls = []

    def blocked_once(path, target):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError()
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", blocked_once)
    write(tmp_path / "state", {"status": "finished"})
    assert len(calls) == 2


def test_sweep_version_and_recovery(client, monkeypatch):
    # Hold the queued jobs behind a reservation while checking their pinned versions.
    studio.save("hosts", {"reserved": {"mode": "worker", "port": 9512, "slots": 0}})
    spec = {
        "yaml": client.get("/api/v1/init").json()["agents"]["cabinet"],
        "operation": "train",
        "samples": [{"observation": {}}],
        "host": "reserved",
        "request_id": str(uuid.uuid4()),
        "seeds": [1, 2, 3, 4, 5],
        "rates": [0.1, 0.01, 0.001],
    }
    ids = client.post("/api/v1/runs", json=spec).json()
    assert len(set(ids)) == 15
    jobs = [studio.detail(uid) for uid in ids]
    assert len({j["snapshot"] for j in jobs}) == 1
    assert len({(j["spec"]["seed"], j["spec"]["lr"]) for j in jobs}) == 15
    assert all(j["status"] == "queued" for j in jobs)


def test_prioritize_verified_resume_only(client):
    job = {
        "spec": {
            "host": "local",
            "device": "auto",
            "memory": 100,
            "priority": 4,
            "preempt": True,
        }
    }
    existing = {
        "host": "local",
        "gpu": 2,
        "id": "fixture",
        "status": "running",
        "spec": {"operation": "train", "priority": 1},
        "events": [],
    }
    devices = {"local": [{"id": 2, "free": 400, "load": 95}]}
    assert studio.placement(job, [existing], devices) is None
    assert studio.get("control:fixture") is None
    existing["events"].append({"kind": "checkpoint", "sha256": "verified"})
    assert studio.placement(job, [existing], devices) is None
    assert studio.get("control:fixture") == "pause"


def test_new_agent_without_ui_changes(client):
    yaml = """predicates: [latched]
actions:
  latch:
    effects: {latched: true}
goal: {latched: true}
"""
    spec = {
        "yaml": yaml,
        "operation": "train",
        "epochs": 1,
        "samples": [{"observation": {"latched": False}}],
        "request_id": str(uuid.uuid4()),
    }
    uid = client.post("/api/v1/runs", json=spec).json()[0]
    wait(client, uid)
    spec.update(
        operation="plan", checkpoint=uid + "/epoch-1.pt", request_id=str(uuid.uuid4())
    )
    prediction = wait(client, client.post("/api/v1/runs", json=spec).json()[0])[
        "events"
    ][-1]
    assert prediction["task_success"] and prediction["plan"] == [
        {"name": "latch", "params": {}}
    ]


def test_native_lifecycle_subscription():
    from domiknows.embodiedAgent.lifecycle import Run, observe_events

    events = []
    run = Run({"new": object()})
    with observe_events(lambda kind, **values: events.append((kind, values))):
        run.record("new", "loss", 0.125)
    run.record("new", "loss", 1)
    assert len(events) == 1
    assert events[0][1]["new.loss"] == 0.125


@pytest.mark.parametrize("gpu", [None, 3])
def test_native_worker_environment(tmp_path, monkeypatch, gpu):
    import json
    import zipfile

    from . import worker

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_DATASETS_CACHE", "/shared/read-only")
    monkeypatch.setenv("HF_HOME", "/shared/models")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("STUDIO_TOKEN_HOST", "secret")
    with zipfile.ZipFile("src.zip", "w"):
        pass
    worker.write("job.json", {"gpu": gpu, "snapshot": worker.digest("src.zip")})
    (tmp_path / "outcome").write_text("completed")
    captured = {}

    class Finished:
        pid = 123
        returncode = 0

        def poll(self):
            return self.returncode

    def launch(*args, env, **kwargs):
        captured.update(env)
        return Finished()

    monkeypatch.setattr(worker.subprocess, "Popen", launch)
    worker.supervise()
    assert captured["CUDA_VISIBLE_DEVICES"] == ("" if gpu is None else str(gpu))
    assert captured["HF_HOME"] == "/shared/models"
    assert captured["HF_DATASETS_CACHE"] == str((tmp_path / "datasets-cache").resolve())
    assert "STUDIO_TOKEN_HOST" not in captured
    assert json.loads((tmp_path / "state").read_text())["status"] == "completed"


def test_packaged_snapshot_uses_only_manifest(tmp_path, monkeypatch):
    import subprocess
    import zipfile
    from unittest.mock import Mock

    from domiknows.embodiedAgent.agent_studio import snapshot

    root = tmp_path / "runtime"
    root.mkdir()
    manifest = root / "studio-manifest.txt"
    manifest.write_text("worker.py\nexample.yaml\n")
    (root / "worker.py").write_text("print('ok')")
    (root / "example.yaml").write_text("agent: cabinet")
    (root / "unlisted.py").write_text("private")
    monkeypatch.setattr(snapshot, "ROOT", root)
    monkeypatch.setattr(snapshot, "MANIFEST", manifest)
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=AssertionError))
    key, revision = snapshot.snapshot(tmp_path / "store", ["example.yaml"])
    assert revision == "package-" + key
    with zipfile.ZipFile(tmp_path / "store" / (key + ".zip")) as archive:
        assert archive.namelist() == ["worker.py"]
    manifest.write_text("../foreign.py")
    with pytest.raises(ValueError):
        list(snapshot.candidates())
