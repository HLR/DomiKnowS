"""Authenticated client for an independent, stateless rdfsharp-ts service."""

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

VERSION = "1.0.0-object-2"
ROOT = Path(__file__).parent


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def call(endpoint, token, body=None):
    target = urlsplit(endpoint)
    if target.scheme != "https" and not (
        target.scheme == "http" and target.hostname in {"127.0.0.1", "localhost", "::1"}
    ):
        raise ValueError("Remote reasoning requires HTTPS")
    url = endpoint.rstrip("/") + ("/v1/reason" if body else "/v1/health")
    req = Request(
        url,
        data=json.dumps(body).encode() if body else None,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    with build_opener(NoRedirect).open(req, timeout=12 if body else 2) as res:
        value = json.load(res)
    if value.get("version") != VERSION or (
        body and value.get("revision") != body["revision"]
    ):
        raise RuntimeError("Incompatible reasoning service or stale revision")
    return value


def node():
    for path in (Path(sys.executable).parent / "node",):
        if path.is_file():
            return str(path)
    try:
        from importlib.metadata import distribution

        dist = distribution("nodejs-wheel-binaries")
        for path in dist.files or []:
            if path.name in ("node.exe", "node"):
                return str(dist.locate_file(path))
    except ImportError:
        pass
    if exe := shutil.which("node"):
        return exe
    raise RuntimeError(
        "Install the Studio dependencies (nodejs-wheel-binaries) on this host"
    )


def local():
    from filelock import FileLock

    directory = (
        Path(os.environ.get("STUDIO_HOME", Path.home() / ".agent-studio")) / "reasoning"
    )
    directory.mkdir(exist_ok=True, parents=True, mode=0o700)
    # Copy to a stable location so completed job directories can be archived.
    bundle = json.loads((ROOT / "rdfsharp.json").read_text(encoding="utf8"))
    files = {name: bundle[name].encode() for name in ("server.cjs", "decision.cjs")}
    identity = hashlib.sha256(b"".join(files.values())).hexdigest()[:20]
    folder = directory / identity
    folder.mkdir(exist_ok=True)
    state = folder / "endpoint.json"
    with FileLock(str(folder / "start.lock"), timeout=20):
        if state.exists():
            try:
                info = json.loads(state.read_text())
                call(**info)
                return info
            except (OSError, ValueError, RuntimeError):
                pass
        for f, content in files.items():
            (folder / f).write_bytes(content)
        token = secrets.token_urlsafe(32)
        env = dict(
            os.environ, RDFSHARP_TOKEN=token, RDFSHARP_PORT="0", RDFSHARP_IDLE="900"
        )
        options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        proc = subprocess.Popen(
            [node(), "server.cjs"],
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            **options,
        )
        with proc.stdout:
            ready = json.loads(proc.stdout.readline())
        info = {"endpoint": f"http://127.0.0.1:{ready['port']}", "token": token}
        call(**info)
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as handle:
            json.dump(info, handle)
        os.replace(handle.name, state)
        return info


def reason(axioms, queries=()):
    endpoint = os.environ.get("RDFSHARP_ENDPOINT")
    settings = (
        {"endpoint": endpoint, "token": os.environ["RDFSHARP_TOKEN"]}
        if endpoint
        else local()
    )
    payload = {"axioms": axioms, "queries": queries}
    payload["revision"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return call(**settings, body=payload)
