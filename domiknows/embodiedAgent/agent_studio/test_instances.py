import json
import sqlite3
import time
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from . import app as studio
from . import instances


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "HOME", tmp_path)
    monkeypatch.setattr(studio, "DB", tmp_path / "catalog.db")
    uid = "a" * 32
    job = dict(
        id=uid,
        created=1,
        status="running",
        heartbeat=time.time(),
        spec=dict(operation="train"),
        events=[dict(kind="rollout")],
        tail="worker log",
    )
    for name in ("live", "archive"):
        folder = tmp_path / name
        folder.mkdir()
        with sqlite3.connect(folder / "catalog.db") as db:
            db.execute("create table catalog(k text primary key, v text)")
            data = job if name == "live" else dict(job, heartbeat=2)
            db.execute(
                "insert into catalog values (?,?)", ("job:" + uid, json.dumps(data))
            )
    (tmp_path / "instances.json").write_text(json.dumps({"live": {"port": 8738}}))
    return TestClient(studio.app, headers={"x-studio": "1"}), job


def test_isolated_catalogs_and_stale_status(dashboard):
    client, job = dashboard
    data = client.get("/api/v1/instance-runs").json()
    assert not data["errors"]
    rows = {r["instance"]: r for r in data["jobs"]}
    assert rows["archive"]["status"] == "stale"
    assert rows["live"]["status"] == "running"
    assert rows["live"]["counts"]["rollout"] == 1
    assert "tail" not in rows["live"]
    path = "/api/v1/instance-runs/archive/" + job["id"]
    assert client.get(path).json()["tail"] == "worker log"
    assert client.post(path + "/cancel").status_code == 400
    assert client.get("/api/v1/runs").json() == []
    assert studio.runs() == []
    assert client.get("/api/v1/instance-runs/unknown/" + job["id"]).status_code == 404


def test_controls_require_matching_owner(dashboard, monkeypatch):
    client, job = dashboard
    factory = Mock()
    monkeypatch.setattr(instances.http.client, "HTTPConnection", factory)
    conn = factory.return_value

    def reply(data):
        response = Mock(status=200)
        response.read.return_value = json.dumps(data).encode()
        return response

    conn.getresponse.side_effect = [
        reply(dict(job, created=2)),
        reply(job),
        reply(True),
    ]
    path = "/api/v1/instance-runs/live/" + job["id"] + "/pause"
    assert client.post(path).status_code == 409
    assert conn.request.call_count == 1
    assert client.post(path).json() is True
    factory.assert_called_with("127.0.0.1", 8738, timeout=15)
    assert conn.request.call_args.args[:2] == (
        "POST",
        "/api/v1/runs/" + job["id"] + "/pause",
    )
    assert studio.get("control:" + job["id"]) is None
