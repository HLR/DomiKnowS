"""Local-only HTTP API, durable catalog and queue."""

import itertools
import json
import math
import os
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .snapshot import ROOT, candidates, snapshot
from .transport import Host
from .worker import digest, write

HOME = Path(os.environ.get("STUDIO_HOME", Path.home() / ".agent-studio")).resolve()
HOME.mkdir(parents=True, exist_ok=True)
DB = HOME / "catalog.db"
LOCK = threading.RLock()


def db():
    conn = sqlite3.connect(DB, timeout=30)
    conn.execute("create table if not exists catalog (k text primary key, v text)")
    return conn


def get(key, default=None):
    with db() as con:
        row = con.execute("select v from catalog where k=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def save(key, val):
    with db() as con:
        con.execute(
            "insert or replace into catalog values (?,?)",
            (key, json.dumps(val, allow_nan=False)),
        )


def runs():
    with db() as con:
        return [
            json.loads(v)
            for (v,) in con.execute(
                "select v from catalog where k like 'job:%' order by rowid desc"
            )
        ]


def host(name):
    if name == "local":
        return Host({"mode": "local"}, HOME)
    return Host(get("hosts", {})[name], HOME)


class Job(BaseModel):
    name: str = "custom"
    yaml: str
    operation: str = Field(
        pattern="^(validate|plan|train|batch|replay|native-train|native-evaluate)$"
    )
    samples: list[dict] = Field(min_length=1)
    seed: int = 42
    epochs: int = Field(default=5, ge=1, le=100000)
    lr: float = Field(default=0.03, gt=0, allow_inf_nan=False)
    host: str = "local"
    device: str = Field(default="cpu", pattern="^(cpu|auto|[0-9]+)$")
    memory: int = Field(default=0, ge=0)
    priority: int = 0
    preempt: bool = False
    joint: bool = False
    args: list[str] = []
    checkpoint: str = ""
    dataset: str = Field(default="", pattern="^([a-f0-9]{64})?$")
    exclude: list[str] = []
    seeds: list[int] = []
    rates: list[float] = []
    request_id: uuid.UUID
    resume: str = ""
    adapter: str = "builtin"


def artifact(ref):
    uid, name = ref.split("/")
    job = get("job:" + uid)
    if not job or not any(e.get("file") == name for e in job["events"]):
        raise ValueError("Unknown checkpoint")
    path = HOME / uid / name
    expected = next(e.get("sha256") for e in job["events"] if e.get("file") == name)
    if not expected:
        raise ValueError("No verified checkpoint hash")
    if not path.exists():
        host(job["host"]).fetch(uid, path)
    if digest(path) != expected:
        raise ValueError("Checkpoint changed")
    return path, expected


def submit(req):
    batch = str(req.request_id)
    if old := get("request:" + batch):
        return old
    if len(req.seeds or [1]) * len(req.rates or [1]) > 200:
        raise ValueError("Sweep exceeds 200 runs")
    data = req.model_dump(mode="json")
    if req.resume:
        prior = get("job:" + req.resume)
        if not prior or prior["status"] != "paused":
            raise ValueError("Resume needs a paused run")
        source, rev = prior["snapshot"], prior["revision"]
        data = prior["spec"].copy()
        data["checkpoint"] = req.resume + "/" + prior["events"][-1]["file"]
        data["resume"] = req.resume
        data["seeds"] = data["rates"] = []
    else:
        source, rev = snapshot(HOME / "sources", req.exclude)
    if data["checkpoint"]:
        path, data["artifact"] = artifact(data["checkpoint"])
    ids = []
    for seed, rate in itertools.product(
        data["seeds"] or [data["seed"]], data["rates"] or [data["lr"]]
    ):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid learning rate")
        uid = uuid.uuid5(req.request_id, str(len(ids))).hex
        ids.append(uid)
        if get("job:" + uid):
            continue
        d = HOME / uid
        d.mkdir(exist_ok=True)
        if data.get("dataset") and not (d / "data.zip").exists():
            os.link(HOME / "datasets" / (data["dataset"] + ".zip"), d / "data.zip")
        if data["checkpoint"]:
            shutil.copyfile(path, d / "input.pt")
        (d / "agent.yaml").write_text(data["yaml"], encoding="utf8")
        spec = dict(data, seed=seed, lr=rate, snapshot=source)
        save(
            "job:" + uid,
            {
                "id": uid,
                "spec": spec,
                "snapshot": source,
                "revision": rev,
                "created": time.time(),
                "status": "queued",
                "events": [],
                "cursor": 0,
                "host": data["host"],
                "batch": batch,
            },
        )
    save("request:" + batch, ids)
    return ids


def placement(job, active, probes):
    s = job["spec"]
    hosts = get("hosts", {})

    def endpoint(name):
        config = hosts.get(name, {})
        if config.get("mode") == "ssh":
            return ("ssh", config["alias"])
        if config.get("mode") == "worker":
            return ("worker", int(config["port"]))
        return ("host", name)

    choices = []
    for name in ["local", *hosts] if s["host"] == "auto" else [s["host"]]:
        cfg = hosts.get(name, {})
        # Multiple profiles can target the same SSH machine or worker.
        busy = [x for x in active if endpoint(x["host"]) == endpoint(name)]
        if s["device"] == "cpu":
            if sum(x.get("gpu") is None for x in busy) < int(cfg.get("slots", 2)):
                return name, None
            continue
        if name not in probes:
            try:
                target = host(name)
                probes[name] = target.call("probe")
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                if s["host"] != "auto":
                    raise
                probes[name] = []
        for card in probes[name]:
            i = card["id"]
            if str(i) != s["device"] and s["device"] != "auto":
                continue
            if i in cfg.get("reserved", []) or any(x.get("gpu") == i for x in busy):
                continue
            if card["free"] >= s["memory"] and card["load"] <= cfg.get("maxLoad", 85):
                choices.append((card["load"], -card["free"], name, i))
    if choices:
        return min(choices)[2:]
    if s["preempt"] and s["device"] != "cpu":
        for task in sorted(active, key=lambda x: x["spec"]["priority"]):
            if (
                task["status"] == "running"
                and task["spec"]["operation"] == "train"
                and task["spec"].get("adapter", "builtin") == "builtin"
                and task["spec"]["priority"] < s["priority"]
                and task.get("gpu") is not None
                and s["host"] in ("auto", task["host"])
                and s["device"] in ("auto", str(task["gpu"]))
                and any(
                    e["kind"] == "checkpoint" and e.get("sha256")
                    for e in task["events"]
                )
            ):
                save("control:" + task["id"], "pause")
                save("restart:" + task["id"], True)
                break
    return None


ACTIVE = {"starting", "running", "staging"}


def launch(job):
    uid = job["id"]
    d = HOME / uid
    h = host(job["host"])
    environment = h.call("inspect")
    if not environment["compatible"]:
        raise ValueError(
            f"Check Python, Torch and PyYAML on {job['host']}: {environment}"
        )
    job["environment"] = environment
    archive = HOME / "sources" / (job["snapshot"] + ".zip")
    if not (d / "src.zip").exists():
        os.link(archive, d / "src.zip")
    import zipfile

    with zipfile.ZipFile(archive) as z:
        worker = "domiknows/embodiedAgent/agent_studio/worker.py"
        # Resume runs pinned to snapshots from before Studio moved into the package.
        if worker not in z.namelist():
            worker = "agent_studio/worker.py"
        (d / "worker.py").write_bytes(z.read(worker))
    write(d / "job.json", dict(job["spec"], gpu=job["gpu"]))
    for name in (
        "worker.py",
        "job.json",
        "agent.yaml",
        "src.zip",
        "input.pt",
        "data.zip",
    ):
        if (d / name).exists():
            h.upload(uid, d / name)
    job["status"] = "starting"
    save("job:" + uid, job)
    h.call("start", uid)


def poll(job):
    uid = job["id"]
    h = host(job["host"])
    if cmd := get("control:" + uid):
        h.call(cmd, uid)
        save("control:" + uid, None)
    report = h.call("status", uid, cursor=job["cursor"])
    events = report.pop("events")
    for e in events:
        if e.get("file") and not e.get("sha256"):
            e["sha256"] = h.call("hash", uid, file=e["file"])
    job.update(report)
    job["events"].extend(events)
    job.pop("error", None)
    if job["status"] == "starting" and time.time() - job["started"] > 60:
        h.call("start", uid)


def tick():
    jobs = runs()
    active = [j for j in jobs if j["status"] in ACTIVE]
    probes = {}
    for job in sorted(
        jobs,
        key=lambda j: (j["status"] == "queued", -j["spec"]["priority"], j["created"]),
    ):
        uid = job["id"]
        try:
            if job["status"] == "paused" and get("restart:" + uid):
                with LOCK:
                    submit(
                        Job(
                            **dict(
                                job["spec"],
                                resume=uid,
                                request_id=uuid.uuid5(uuid.NAMESPACE_URL, uid),
                            )
                        )
                    )
                save("restart:" + uid, None)
                continue
            if job["status"] == "queued":
                if get("control:" + uid) == "cancel":
                    job["status"] = "cancelled"
                else:
                    where = placement(job, active, probes)
                    if not where:
                        job["error"] = "Waiting for compatible free capacity"
                    else:
                        job.update(
                            host=where[0],
                            gpu=where[1],
                            status="staging",
                            started=time.time(),
                        )
                        job.pop("error", None)
                        save("job:" + uid, job)
                        active.append(job)
                        launch(job)
            elif job["status"] == "staging":
                launch(job)
            elif job["status"] in ACTIVE:
                poll(job)
            else:
                continue
        except Exception as e:  # noqa: BLE001 - isolate transport failures per job
            job["error"] = str(e)
            if job["status"] in ("queued", "staging"):
                job["status"] = "failed"
        save("job:" + uid, job)


@asynccontextmanager
async def lifespan(app):
    stop = threading.Event()

    def schedule():
        while not stop.wait(1):
            try:
                tick()
            except Exception:  # noqa: BLE001 - retain queue after unexpected scheduler errors
                import traceback

                traceback.print_exc()

    thread = threading.Thread(target=schedule, daemon=True)
    thread.start()
    yield
    stop.set()


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def local_only(req: Request, call_next):
    if req.url.hostname not in ("127.0.0.1", "localhost", "testserver") or (
        req.method != "GET"
        and (
            req.headers.get("x-studio") != "1"
            or req.headers.get("origin", str(req.base_url).rstrip("/"))
            != str(req.base_url).rstrip("/")
        )
    ):
        return JSONResponse({"error": "Use the local studio origin"}, 403)
    return await call_next(req)


@app.get("/api/v1/init")
def init():
    from importlib.metadata import entry_points

    examples = ROOT / "domiknows/embodiedAgent/examples"
    return {
        "agents": {p.stem: p.read_text() for p in examples.glob("*.yaml")},
        "adapters": [
            "builtin",
            *[ep.name for ep in entry_points(group="domiknows.studio")],
        ],
        "workspace": get("workspace"),
        "hosts": get("hosts", {}),
        "devices": inventory_local(),
        "datasets": get("datasets", {}),
    }


@app.post("/api/v1/datasets")
def import_data(data: dict):
    from .catalog import build_dataset

    try:
        entry = build_dataset(data["path"], HOME / "datasets")
        entry["name"] = Path(data["path"]).name
        with LOCK:
            entries = get("datasets", {})
            entries[entry["version"]] = entry
            save("datasets", entries)
        return entries
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


def inventory_local():
    return host("local").call("probe")


@app.post("/api/v1/hosts/{name}/inspect")
def inspect_host(name: str):
    try:
        target = host(name)
        return target.call("inspect")
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/v1/sources")
def files():
    return list(candidates())


@app.put("/api/v1/{key}")
def update(key: str, data: dict):
    if key not in ("workspace", "hosts"):
        raise HTTPException(404)
    if key == "hosts":
        for name, cfg in data.items():
            if name in ("local", "auto") or cfg.get("mode") not in ("ssh", "worker"):
                raise HTTPException(400, "Invalid host")
        for j in runs():
            if j["status"] in ACTIVE and get("hosts", {}).get(j["host"]) != data.get(
                j["host"]
            ):
                raise HTTPException(409, "Cannot change an active host")
    save(key, data)
    return True


@app.post("/api/v1/runs")
def queue(req: Job):
    with LOCK:
        try:
            return submit(req)
        except Exception as e:
            raise HTTPException(400, str(e)) from e


@app.get("/api/v1/runs")
def listing():
    return runs()


@app.get("/api/v1/runs/{uid}")
def detail(uid: str):
    return get("job:" + uid)


@app.post("/api/v1/runs/{uid}/{action}")
def control(uid: str, action: str):
    j = detail(uid)
    if (
        not j
        or action not in ("cancel", "pause")
        or action == "pause"
        and j["spec"]["operation"] != "train"
    ):
        raise HTTPException(400)
    save("control:" + uid, action)
    return True


@app.get("/api/v1/runs/{uid}/events")
def stream(uid: str, cursor: int = 0):
    def events():
        n = cursor
        while j := detail(uid):
            for event in j["events"][n:]:
                n += 1
                yield f"id: {n}\ndata: {json.dumps(event)}\n\n"
            if j["status"] not in ACTIVE | {"queued"}:
                break
            time.sleep(1)

    return StreamingResponse(events(), media_type="text/event-stream")


app.mount(
    "/",
    StaticFiles(
        directory=Path(__file__).parent / "ui/dist", html=True, check_dir=False
    ),
)
