"""Read sibling Studio catalogs without importing their jobs into the scheduler."""

import http.client
import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException


def sources(home):
    settings = home / "instances.json"
    configured = (
        json.loads(settings.read_text(encoding="utf-8-sig"))
        if settings.exists()
        else {}
    )
    found = {}
    for db in home.glob("*/catalog.db"):
        if db.resolve() == db and db.is_file():
            found[db.parent.name] = (db, None)
    for name, cfg in configured.items():
        if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
            raise ValueError("Invalid Studio instance name")
        db = (home / cfg.get("home", name) / "catalog.db").resolve()
        port = cfg.get("port")
        if port is not None and (type(port) is not int or not 1 <= port <= 65535):
            raise ValueError("Invalid Studio port")
        if db != home / "catalog.db":
            found[name] = (db, port)
    return found


def connect(db):
    return sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)


def summary(job):
    # Keep only the most recent signals needed by the list, never the log or traces.
    signals = {}
    counts = {"prediction": 0, "rollout": 0}
    for index, event in enumerate(job.get("events", [])):
        kind = event.get("kind")
        if kind in counts:
            counts[kind] += 1
        if kind in ("optimizer", "native_summary", "reference", "prediction"):
            signals[kind] = index
        if event.get("stage") and kind not in ("optimizer", "native_summary"):
            signals["stage"] = index
        if "epoch" in event and event.get("total"):
            signals["epoch"] = index
    fields = (
        "kind",
        "stage",
        "epoch",
        "total",
        "step",
        "optimizer_steps",
        "sample",
        "index",
    )
    events = [
        {k: v for k, v in job["events"][i].items() if k in fields}
        for i in sorted(set(signals.values()))
    ]
    keys = (
        "id",
        "status",
        "host",
        "pid",
        "gpu",
        "batch",
        "created",
        "started",
        "heartbeat",
        "finished",
        "cursor",
        "error",
        "log",
    )
    spec = job["spec"]
    return {
        **{key: job[key] for key in keys if key in job},
        "spec": {
            k: spec.get(k)
            for k in ("name", "operation", "device", "seed", "adapter", "resume")
        },
        "samplesCount": len(spec.get("samples", [])),
        "counts": counts,
        "events": events,
    }


@lru_cache(maxsize=32)
def read_summaries(db, stamp):
    with closing(connect(db)) as con:
        return [
            summary(json.loads(v))
            for v, in con.execute("select v from catalog where k like 'job:%'")
        ]


def listing(home):
    jobs, errors = [], []
    for name, (db, port) in sources(home).items():
        try:
            wal = Path(str(db) + "-wal")
            stamp = (
                db.stat().st_mtime_ns,
                wal.stat().st_mtime_ns if wal.exists() else None,
            )
            for item in read_summaries(db, stamp):
                row = dict(item, instance=name, port=port)
                status = row["status"]
                if status in ("starting", "running", "staging", "queued"):
                    last = (
                        row.get("heartbeat")
                        or row.get("started")
                        or row.get("created")
                        or 0
                    )
                    if status != "queued" and time.time() - last > 180:
                        row.update(status="stale", lastStatus=status)
                jobs.append(row)
        except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
            errors.append(f"{name}: {exc}")
    return {"jobs": jobs, "errors": errors}


def detail(home, name, uid):
    source = sources(home).get(name)
    if not source or not re.fullmatch("[a-f0-9]{32}", uid):
        raise HTTPException(404, "Unknown Studio run")
    db, port = source
    with closing(connect(db)) as con:
        row = con.execute("select v from catalog where k=?", ("job:" + uid,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown Studio run")
    return dict(json.loads(row[0]), instance=name, port=port)


def control(home, name, uid, action):
    job = detail(home, name, uid)
    if not job["port"] or action not in ("pause", "cancel", "resume"):
        raise HTTPException(400, "No configured Studio owner or invalid action")
    # Only use a locally configured loopback owner. Never follow redirects or
    # accept an arbitrary destination or job specification from the browser.
    conn = http.client.HTTPConnection("127.0.0.1", job["port"], timeout=15)
    path = "/api/v1/runs/" + uid
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        owner = json.loads(response.read()) if response.status == 200 else None
        if not owner or owner["id"] != uid or owner["created"] != job["created"]:
            raise HTTPException(409, "Studio owner no longer matches this run")
        allowed = {
            "pause": {"running"},
            "resume": {"paused"},
            "cancel": {"queued", "staging", "starting", "running"},
        }
        if owner["status"] not in allowed[action]:
            raise HTTPException(409, "Run status changed")
        body = {}
        if action == "resume":
            path = "/api/v1/runs"
            body = dict(
                owner["spec"],
                request_id=str(uuid.uuid4()),
                resume=uid,
                seeds=[],
                rates=[],
            )
        else:
            path += "/" + action
        conn.request(
            "POST",
            path,
            json.dumps(body),
            {"X-Studio": "1", "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise HTTPException(response.status, result.get("detail", "Control failed"))
        return result
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        raise HTTPException(502, "Cannot reach the owning Studio instance") from exc
    finally:
        conn.close()
