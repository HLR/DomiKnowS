"""Launch the same packaged Studio runtime from pipx and npx."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv
import zipfile


def unpack(home):
    bundle = Path(__file__).with_name("runtime.zip")
    key = hashlib.sha256(bundle.read_bytes()).hexdigest()[:20]
    root = home / "runtime" / key
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            with zipfile.ZipFile(bundle) as archive:
                archive.extractall(tmp)
            try:
                Path(tmp).rename(root)
            except FileExistsError:
                pass  # Another launch finished extracting the same release.
    return root


def interpreter(root, env, refresh):
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    uv = shutil.which("uv")
    if not python.is_file():
        if env.exists() and (not env.is_dir() or any(env.iterdir())):
            sys.exit(f"Expected an empty directory or a Python venv at {env}")
        if uv:
            subprocess.run([uv, "venv", "--python", "3.12", env], check=True)
        elif sys.version_info >= (3, 12):
            venv.create(env, with_pip=True)
        else:
            sys.exit("Install uv or standalone Python 3.12+ to run Studio.")
    if not (env / "pyvenv.cfg").is_file() or (env / "conda-meta").exists():
        sys.exit(f"Expected a Python virtual environment at {env}")
    requirements = root / "studio-requirements.txt"
    marker = env / ".studio-installed"
    if (
        refresh
        or not marker.exists()
        or marker.read_bytes() != requirements.read_bytes()
    ):
        print("Installing Studio dependencies including PyTorch...", flush=True)
        install = (
            [uv, "pip", "install", "--python", python]
            if uv
            else [python, "-m", "pip", "install"]
        )
        subprocess.run([*install, "-r", requirements], check=True)
        marker.write_bytes(requirements.read_bytes())
    return python


def main():
    parser = argparse.ArgumentParser(prog="embodied-agent-studio")
    parser.add_argument("--port", type=int, default=8731)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument(
        "--refresh", action="store_true", help="Recheck Python dependencies"
    )
    parser.add_argument(
        "--environment", type=Path, help="Python venv to create or reuse"
    )
    args = parser.parse_args()
    if os.environ.get("CONDA_PREFIX"):
        parser.error("Leave Conda before starting Studio")
    home = Path(os.environ.get("STUDIO_HOME", Path.home() / ".agent-studio")).resolve()
    os.environ["STUDIO_HOME"] = str(home)
    root = unpack(home)
    env = (args.environment or home / "venv").absolute()
    try:
        python = interpreter(root, env, args.refresh)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    # Never import modules from the caller's working directory.
    os.environ.pop("PYTHONPATH", None)
    os.chdir(root)
    command = [
        str(python),
        "-m",
        "domiknows.embodiedAgent.agent_studio",
        "--port",
        str(args.port),
    ]
    if args.worker:
        command.append("--worker")
    else:
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
    if os.name == "nt":
        raise SystemExit(subprocess.call(command))
    os.execv(str(python), command)


if __name__ == "__main__":
    main()
