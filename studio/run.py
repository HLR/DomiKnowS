"""Bootstrap Embodied Agent Studio from the root of a trusted checkout."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

STUDIO = Path("domiknows/embodiedAgent/agent_studio")
UI = STUDIO / "ui"
UI_ASSETS = ("app.js", "preview.js", "app.css", "lasso.css", "index.html")
REQUIREMENTS = STUDIO / "requirements.txt"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def matches(marker, value):
    return marker.is_file() and marker.read_text() == value


def prepare_python(env, refresh):
    py = env / PYTHON
    uv = shutil.which("uv")
    if not py.is_file():
        if env.exists() and (not env.is_dir() or any(env.iterdir())):
            sys.exit(f"Expected a virtual environment or empty directory at {env}")
        print(f"Creating {env}", flush=True)
        if uv:
            subprocess.run([uv, "venv", "--python", "3.12", env], check=True)
        elif sys.version_info >= (3, 12):
            venv.create(env, with_pip=True)
        else:
            sys.exit("Install Python 3.12+ or uv to create the Studio environment.")
    if not (env / "pyvenv.cfg").is_file() or (env / "conda-meta").exists():
        sys.exit(f"Expected a standalone Python virtual environment at {env}")
    marker = env / ".studio-requirements"
    key = fingerprint([Path("pyproject.toml"), REQUIREMENTS])
    if refresh or not matches(marker, key):
        installed = (
            subprocess.run(
                [
                    py,
                    "-I",
                    "-c",
                    "from importlib.metadata import version; version('domiknows')",
                ],
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        install = [py, "-m", "pip", "install"]
        if uv:
            install = [uv, "pip", "install", "--python", py]
        if not installed or env == Path("studio/.venv"):
            install.extend(["-e", "."])
        print("Checking Studio dependencies", flush=True)
        subprocess.run([*install, "-r", REQUIREMENTS], check=True)
        marker.write_text(key)
    return py


def prepare_ui(refresh):
    deps = fingerprint([UI / "package.json", UI / "package-lock.json"])
    sources = sorted(
        p for p in UI.iterdir() if p.suffix in {".ts", ".tsx", ".css", ".html", ".mjs", ".json"}
    )
    key = deps + fingerprint([*sources,UI.parents[1] / "rdfsharp.json",UI.parents[1] / "world.json"])
    dist = UI / "dist"
    marker = dist / ".studio-build"
    if (
        not refresh
        and matches(marker, key)
        and all((dist / name).is_file() for name in UI_ASSETS)
    ):
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        sys.exit("Install Node.js with npm to build Studio.")
    modules = UI / "node_modules" / ".studio-deps"
    if refresh or not matches(modules, deps):
        subprocess.run([npm, "ci", "--include=dev"], cwd=UI, check=True)
        modules.write_text(deps)
    subprocess.run([npm, "run", "build"], cwd=UI, check=True)
    marker.write_text(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8731)
    parser.add_argument(
        "--environment", type=Path, help="Python venv to create or reuse"
    )
    parser.add_argument(
        "--worker", action="store_true", help="Skip UI and serve a worker"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="Recheck dependencies and rebuild"
    )
    args = parser.parse_args()
    if not REQUIREMENTS.is_file():
        parser.error("Run from the DomiKnowS checkout root")
    if (
        os.environ.get("CONDA_PREFIX")
        or (Path(sys.base_prefix) / "conda-meta").exists()
    ):
        parser.error("Use a standalone Python interpreter")
    default = Path(".venv") if Path(".venv").is_dir() else Path("studio/.venv")
    py = prepare_python(args.environment or default, args.refresh)
    command = [
        str(py),
        "-m",
        "domiknows.embodiedAgent.agent_studio",
        "--port",
        str(args.port),
    ]
    if args.worker:
        command.append("--worker")
    else:
        prepare_ui(args.refresh)
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
    if os.name == "nt":
        raise SystemExit(subprocess.call(command))
    os.execv(str(py), command)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
