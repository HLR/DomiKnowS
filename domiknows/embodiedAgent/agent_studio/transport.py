"""One RPC contract for local, OpenSSH and tunnelled persistent workers."""

import base64
import hmac
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from .worker import digest, idle_inventory, inventory, status
else:
    from worker import digest, idle_inventory, inventory, status


def rpc(root, msg):
    action = msg["op"]
    if action == "inspect":
        from importlib.metadata import distributions

        versions = {p.name: p.version for p in distributions() if p.name}
        errors = []
        devices = inventory(errors=errors)
        return {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "devices": devices,
            "gpu_probe_error": errors[0] if errors else None,
            "packages": {
                name: versions.get(name)
                for name in ("torch", "PyYAML", "transformers", "numpy")
            },
            "compatible": sys.version_info >= (3, 12)
            and not os.getenv("CONDA_PREFIX")
            and not (Path(sys.base_prefix) / "conda-meta").exists()
            and all(versions.get(n) for n in ("torch", "PyYAML")),
        }
    if action == "probe":
        return idle_inventory() if msg.get("idle_only") else inventory()
    uid = msg["id"]
    if not re.fullmatch("[a-f0-9]{32}", uid):
        raise ValueError("Invalid run")
    d = root / uid
    d.mkdir(exist_ok=True, parents=True)
    if action == "automata":
        # A revision can be consumed only once, even after an SSH retry.
        revision = msg["revision"]
        choice = msg.get("choice")
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid automata command")
        if "rules" in msg and "choice" not in msg and isinstance(msg["rules"], dict):
            payload = json.dumps({"rules": msg["rules"]})
        elif "rules" not in msg and type(choice) is int and choice >= -3:
            payload = str(choice)
        else:
            raise ValueError("Invalid automata command")
        temp = d / ("command-" + os.urandom(12).hex())
        try:
            temp.write_text(payload, encoding="ascii")
            target = d / f"decision-{revision}"
            if os.name == "nt":
                temp.rename(target)  # Windows rename fails if the destination exists.
            else:
                os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        return True
    file = msg.get("file", "")
    if file not in (
        "job.json",
        "agent.yaml",
        "input.pt",
        "src.zip",
        "data.zip",
        "worker.py",
        "",
    ) and not re.fullmatch(r"[a-zA-Z0-9_-]+\.(pt|jsonl)", file):
        raise ValueError("Invalid artifact")
    path = d / file
    if action == "cached":
        key = msg["key"]
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid cache digest")
        cache = root / "cache" / key
        cache.parent.mkdir(exist_ok=True)
        if cache.exists() and digest(cache) == key:
            if not path.exists():
                os.link(cache, path)
            return digest(path) == key
        if path.exists() and digest(path) == key:
            if not cache.exists():
                os.link(path, cache)
            return True
        return False
    if action == "put":
        if (d / "claimed").exists():
            return False
        data = base64.b64decode(msg["data"])
        with open(path, "wb" if not msg["offset"] else "r+b") as f:
            f.seek(msg["offset"])
            f.write(data)
        return True
    if action == "get":
        with open(path, "rb") as f:
            f.seek(msg["offset"])
            return base64.b64encode(f.read(2097152)).decode()
    if action == "hash":
        return digest(path) if path.is_file() else None
    if action in ("cancel", "pause"):
        (d / action).touch()
        return True
    if action not in ("start", "status"):
        raise ValueError("Unknown command")
    cmd = [sys.executable, "worker.py", action, str(msg.get("cursor", 0))]
    if action == "start":
        subprocess.run(cmd, cwd=d, check=True)
        return True
    return status(msg.get("cursor", 0), d)


_channels = {}
_guard = threading.Lock()


def exchange(key, command, data):
    """Keep the per-host JSON channel open across polls. Never replay a lost reply."""
    with _guard:
        channel = _channels.get(key)
        if channel is None or channel.poll() is not None:
            channel = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
            _channels[key] = channel
        deadline = threading.Timer(90, channel.kill)
        deadline.daemon = True
        deadline.start()
        try:
            channel.stdin.write(data + b"\n")
            channel.stdin.flush()
            line = channel.stdout.readline()
            if not line:
                raise ConnectionError("SSH worker disconnected")
            response = json.loads(line)
        except (OSError, ValueError):
            _channels.pop(key, None)
            channel.kill()
            raise
        finally:
            deadline.cancel()
    if "error" in response:
        raise ValueError(response["error"])
    return response["result"]


class Host:
    def __init__(self, config, root):
        self.cfg = config
        self.root = root
        self.mode = config["mode"]
        self.key = json.dumps(config, sort_keys=True)

    def ssh(self):
        alias = self.cfg["alias"]
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", alias):
            raise ValueError("Use an SSH config alias")
        config = os.environ.get("STUDIO_SSH_CONFIG")
        return [
            "ssh",
            *(["-F", config] if config else []),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            alias,
        ]

    def bootstrap(self):
        if self.mode == "ssh":
            if self.key in _channels and _channels[self.key].poll() is None:
                return
            subprocess.run(
                self.ssh() + ["mkdir -p .agent-studio"], check=True, timeout=20
            )
            for name in ("worker.py", "transport.py"):
                subprocess.run(
                    self.ssh() + ["cat > .agent-studio/" + name],
                    input=Path(__file__).with_name(name).read_bytes(),
                    check=True,
                    timeout=20,
                )

    def call(self, op, uid="", **kw):
        msg = dict(op=op, id=uid, **kw)
        data = json.dumps(msg).encode()
        if self.mode == "local":
            return rpc(self.root, msg)
        if self.mode == "ssh":
            self.bootstrap()
            python = self.cfg["python"]
            if not re.fullmatch(r"/[\w/.-]+", python):
                raise ValueError("Use an absolute Python path")
            prefix = []
            if container := self.cfg.get("container"):
                if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*", container):
                    raise ValueError("Invalid container")
                prefix = [
                    "docker",
                    "exec",
                    "-i",
                    "-e",
                    "HOME=$HOME",
                    "-w",
                    "$HOME",
                    container,
                ]
            if image := self.cfg.get("apptainer"):
                if prefix or not re.fullmatch(r"/[\w/.-]+", image):
                    raise ValueError(
                        "Select one container and use an absolute image path"
                    )
                prefix = ["apptainer", "exec", "--nv", image]
            return exchange(
                self.key,
                self.ssh()
                + prefix
                + [python, "-u", ".agent-studio/transport.py", "stream"],
                data,
            )
        if self.mode != "worker":
            raise ValueError("Invalid host mode")
        port = int(self.cfg["port"])
        key = os.environ["STUDIO_TOKEN_" + str(port)]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/", data, {"Authorization": "Bearer " + key}
        )
        with urllib.request.urlopen(req, timeout=60) as f:
            return json.load(f)

    def upload(self, uid, path):
        if self.mode == "local":
            return
        cached = path.name in ("src.zip", "input.pt", "data.zip")
        key = digest(path)
        if cached and self.call("cached", uid, file=path.name, key=key):
            return
        with path.open("rb") as f:
            while data := f.read(2097152):
                self.call(
                    "put",
                    uid,
                    file=path.name,
                    data=base64.b64encode(data).decode(),
                    offset=f.tell() - len(data),
                )
        if self.call("hash", uid, file=path.name) != key:
            raise ValueError("Remote file verification failed")
        if cached:
            self.call("cached", uid, file=path.name, key=key)

    def fetch(self, uid, path):
        expected = self.call("hash", uid, file=path.name)
        if not expected:
            raise ValueError("Missing artifact")
        if not path.exists() or digest(path) != expected:
            temp = path.with_suffix(".partial")
            with temp.open("wb") as f:
                while data := self.call("get", uid, file=path.name, offset=f.tell()):
                    f.write(base64.b64decode(data))
            if digest(temp) != expected:
                raise ValueError("Corrupt transfer")
            temp.replace(path)
        return expected


def serve(port):
    token = os.environ["STUDIO_TOKEN_" + str(port)]
    if len(token) < 24:
        raise ValueError("Provide a random token of at least 24 characters")

    class Worker(BaseHTTPRequestHandler):
        def do_POST(self):
            if not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            ):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 4000000:
                    raise ValueError()
                result = rpc(
                    Path.home() / ".agent-studio/jobs",
                    json.loads(self.rfile.read(size)),
                )
                data = json.dumps(result).encode()
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ):
                return self.send_error(400)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

    ThreadingHTTPServer(("127.0.0.1", port), Worker).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:] == ["stream"]:
        for line in sys.stdin.buffer:
            try:
                reply = {
                    "result": rpc(Path.home() / ".agent-studio/jobs", json.loads(line))
                }
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                subprocess.SubprocessError,
            ) as exc:
                reply = {"error": str(exc)}
            print(json.dumps(reply), flush=True)
    elif len(sys.argv) > 1:
        serve(int(sys.argv[1]))
    else:
        print(json.dumps(rpc(Path.home() / ".agent-studio/jobs", json.load(sys.stdin))))
