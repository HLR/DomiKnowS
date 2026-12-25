"""Launch Studio from a trusted checkout, or provision a dedicated virtual environment."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8731, type=int)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument(
        "--environment",
        type=Path,
        help="Create or reuse a virtual environment on this host",
    )
    parser.add_argument("--uv", action="store_true")
    args = parser.parse_args()
    if (
        os.environ.get("CONDA_PREFIX")
        or (Path(sys.base_prefix) / "conda-meta").exists()
    ):
        parser.error("Use a standalone Python interpreter")
    if args.environment:
        env = args.environment.resolve()
        py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not py.exists():
            if env.exists() and any(env.iterdir()):
                parser.error("Select an empty directory")
            if args.uv:
                subprocess.run(
                    ["uv", "venv", "--python", sys.executable, str(env)], check=True
                )
            else:
                venv.create(env, with_pip=True)
            install = (
                ["uv", "pip", "install", "--python", str(py)]
                if args.uv
                else [str(py), "-m", "pip", "install"]
            )
            subprocess.run(
                [
                    *install,
                    "-e",
                    ".",
                    "-r",
                    "domiknows/embodiedAgent/agent_studio/requirements.txt",
                ],
                check=True,
            )
        if not (env / "pyvenv.cfg").is_file() or (env / "conda-meta").exists():
            parser.error("Expected a Python virtual environment")
        raise SystemExit(
            subprocess.call(
                [
                    str(py),
                    "-m",
                    "domiknows.embodiedAgent.agent_studio",
                    "--port",
                    str(args.port),
                ]
                + (["--worker"] if args.worker else [])
            )
        )
    if args.worker:
        from .transport import serve

        serve(args.port)
    else:
        import uvicorn

        from .app import app

        if not Path(__file__).with_name("ui").joinpath("dist/index.html").exists():
            parser.error(
                "Build the frontend with npm ci and npm run build in domiknows/embodiedAgent/agent_studio/ui"
            )
        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
