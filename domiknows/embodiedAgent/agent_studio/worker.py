"""Portable job supervisor. Invoked directly or by the loopback worker service."""

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = Path(str(path) + ".new")
    tmp.write_text(json.dumps(data), encoding="utf8")
    for attempt in range(40):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def inventory(*, errors=None):
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        ).splitlines()
        return [
            dict(zip(("id", "free", "load"), map(int, line.split(","))))
            for line in lines
        ]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if errors is not None:
            output = getattr(exc, "output", None)
            errors.append(str(output or exc).strip()[:512])
        return []


def idle_inventory():
    """Fail closed if a worker cannot verify both process and device counters."""
    def query(field):
        return subprocess.check_output(
            ["nvidia-smi", field, "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=6,
        ).splitlines()

    try:
        devices = query("--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu")
        busy = {x.strip() for x in query("--query-compute-apps=gpu_uuid") if x.strip()}
        if any(not x.startswith("GPU-") for x in busy):
            return []
        result = []
        for line in devices:
            index, uuid, free, used, load = (x.strip() for x in line.split(","))
            # Allow the small driver reservation on an otherwise empty device.
            if uuid.startswith("GPU-") and uuid not in busy and int(load) == 0 and 0 <= int(used) <= 4:
                result.append(dict(id=int(index), uuid=uuid, free=int(free), used=int(used), load=0))
        return result
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def unpack_runtime(spec, directory):
    """Keep the live UI bridge current and use the checkpoint's original domain rules."""
    directory = Path(directory).resolve()
    source = directory / "src"
    archive = directory / "src.zip"
    args = spec.get("args", [])
    if spec.get("operation") == "native-live" and spec.get("joint") and "--checkpoint" in args:
        # Studio stores native joint weights in <job>/<output>/<checkpoint>.
        # Inspect the logical path, since the file itself can be a storage link.
        run = Path(args[args.index("--checkpoint") + 1]).parent.parent
        if (run.parent == directory.parent and len(run.name) == 32
                and all(c in "0123456789abcdef" for c in run.name)
                and (run / "job.json").is_file()):
            training = json.loads((run / "job.json").read_text(encoding="utf8"))
            if training.get("operation") != "native-train" or not training.get("joint"):
                raise ValueError("Expected a joint Studio training run")
            original = run / "src.zip"
            if digest(original) != training["snapshot"]:
                raise ValueError("Training source integrity error")
            with zipfile.ZipFile(original) as saved:
                saved.extractall(source)
            bridge = {"domiknows/generation/buchi.py", "domiknows/embodiedAgent/temporal.py",
                      "domiknows/generation/applications/hmm_dfa_buchi_decoder.py",
                      "domiknows/embodiedAgent/bindings.py", "domiknows/embodiedAgent/safety.py",
                      "test_regr/JointEmbodiedAgentInterface/studio_live.py"}
            with zipfile.ZipFile(archive) as current:
                for name in current.namelist():
                    if name in bridge or name.startswith(("domiknows/embodiedAgent/agent_studio/",
                                                          "domiknows/guard/")):
                        current.extract(name, source)
            write(directory / "training-runtime.json", dict(run=run.name, snapshot=training["snapshot"]))
            return
    with zipfile.ZipFile(archive) as current:
        current.extractall(source)


def supervise():
    if (
        os.environ.get("CONDA_PREFIX")
        or (Path(sys.base_prefix) / "conda-meta").exists()
    ):
        raise RuntimeError("Use a standalone Python or virtual environment")
    if sys.version_info < (3, 12):  # noqa: UP036 - worker may be launched by a different remote interpreter
        raise RuntimeError("Python 3.12 or newer is required")
    spec = json.loads(Path("job.json").read_text(encoding="utf8"))
    inherited = {
        k: v for k, v in os.environ.items() if not k.startswith("STUDIO_TOKEN_")
    }
    env = dict(
        inherited,
        PYTHONPATH=str(Path("src").resolve()),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        # Arrow indices and file locks must be writable and isolated from other jobs.
        HF_DATASETS_CACHE=str(Path("datasets-cache").resolve()),
        CUDA_VISIBLE_DEVICES="" if spec["gpu"] is None else str(spec["gpu"]),
    )
    if digest("src.zip") != spec["snapshot"]:
        raise ValueError("Source integrity error")
    if spec.get("artifact") and digest("input.pt") != spec["artifact"]:
        raise ValueError("Checkpoint integrity error")
    if spec.get("dataset"):
        if digest("data.zip") != spec["dataset"]:
            raise ValueError("Dataset integrity error")
        with zipfile.ZipFile("data.zip") as archive:
            archive.extractall("data")
    unpack_runtime(spec, Path.cwd())
    if spec.get("idle_only") and spec["gpu"] is not None:
        while True:
            card = next((c for c in idle_inventory() if c["id"] == spec["gpu"]
                         and c["free"] >= spec["memory"]), None)
            if card is not None:
                break
            if Path("cancel").exists():
                write("state", {"status": "cancelled"})
                return
            time.sleep(10)
        env["CUDA_VISIBLE_DEVICES"] = card["uuid"]
        # A compute-only container may expose many CUDA devices but just
        # Mesa's single software EGL device. CUDA ordinals do not apply there.
        if any(Path("/usr/share/glvnd/egl_vendor.d").glob("*nvidia*.json")):
            env["MUJOCO_EGL_DEVICE_ID"] = str(card["id"])
        write("gpu_check.json", dict(card, verified=time.time()))
        print("Verified idle GPU", card, flush=True)
    with open("log", "ab") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "domiknows.embodiedAgent.agent_studio.worker",
                "execute",
            ],
            stdout=log,
            stderr=log,
            env=env,
        )
        state = {
            "pid": proc.pid,
            "gpu": spec["gpu"],
            "log": str(Path("log").resolve()),
            "status": "running",
        }
        refresh_at = 0.0
        while proc.poll() is None:
            if spec["gpu"] is not None and time.monotonic() >= refresh_at:
                state["device_stats"] = next(
                    (card for card in inventory() if card["id"] == spec["gpu"]), None
                )
                refresh_at = time.monotonic() + 5
            write("state", dict(state, heartbeat=time.time()))
            if Path("cancel").exists():
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                proc.wait()
                break
            time.sleep(0.5)
    status = "failed"
    if Path("cancel").exists():
        status = "cancelled"
    elif proc.returncode == 0 and Path("outcome").exists():
        status = Path("outcome").read_text().strip()
    write(
        "state", dict(state, status=status, exit=proc.returncode, heartbeat=time.time())
    )


def start():
    try:
        Path("claimed").mkdir()
    except FileExistsError:
        return
    with open("log", "ab") as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "supervise"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=os.name != "nt",
            creationflags=0x08000000 if os.name == "nt" else 0,
        )


def status(cursor=0, directory=Path(".")):
    state_file = directory / "state"
    state = (
        json.loads(state_file.read_text())
        if state_file.exists()
        else {"status": "starting"}
    )
    events = []
    if (directory / "events").exists():
        with open(directory / "events", "rb") as f:
            f.seek(cursor)
            for _ in range(500):
                line = f.readline()
                if not line.endswith(b"\n"):
                    break
                events.append(json.loads(line))
                cursor = f.tell()
            if f.read(1) and len(events) == 500:
                state["status"] = "running"
    log = ""
    if (directory / "log").exists():
        with open(directory / "log", "rb") as f:
            f.seek(max(0, (directory / "log").stat().st_size - 12000))
            log = f.read().decode("utf8", "replace")
    return dict(state, events=events, cursor=cursor, tail=log)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "execute":
        from .engine import execute

        Path("outcome").write_text(
            execute(json.loads(Path("job.json").read_text(encoding="utf8")))
        )
    elif command == "start":
        start()
    elif command == "status":
        print(json.dumps(status(int(sys.argv[2]))))
    elif command == "probe":
        print(json.dumps(inventory()))
    elif command == "supervise":
        try:
            supervise()
        except BaseException:
            write("state", {"status": "failed"})
            raise
