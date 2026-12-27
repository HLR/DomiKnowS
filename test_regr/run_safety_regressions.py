"""Run the safety, replay and output-path regressions from the repository root."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile


TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
RUNS = TESTS / "runs"
DEPS = RUNS / ".safety-physics"
SAFETY = TESTS / "JointEmbodiedAgentInterface/transfer/safety"


def install_physics():
    """Supplement the project environment without replacing its Torch or NumPy."""
    if DEPS.exists():
        return
    with tempfile.TemporaryDirectory(dir=RUNS, prefix=".safety-install-") as tmp:
        target = Path(tmp) / "packages"
        subprocess.run([
            "uv", "pip", "install", "--python", sys.executable, "--target", str(target),
            "--no-deps", "dm-control==1.0.54", "dm-env==2.0", "dm-tree==0.1.10",
            "glfw==2.11.1", "labmaze==1.0.6", "lxml==6.2.1", "mujoco==4.2.0",
            "mujoco-core==4.2.0", "mujoco-studio==4.2.0", "mujoco-studio-wasm==4.2.0",
            "pyopengl==4.0.0", "websockets==17.4", "zstandard==0.26.0",
        ], check=True)
        sys.path.insert(0, str(target))
        import zstandard

        # PyPI lacks a CPython 3.12 Windows wheel. Use the matching NumPy 2 build.
        packages = {
            "pybullet-3.25-np2py312h0629aa4_6": "fc16e22993f54ebd9165653865adf23cb1095768c780241c1b1075dbbf7b327b",
            "libzlib-1.3.2-h6590445_4": "49fabae8c6e54e79121eebd0e627f564c6680ae7b7c8bf8c49a604f3002a8a42",
        }
        for package, expected in packages.items():
            path = Path(tmp) / (package + ".conda")
            urllib.request.urlretrieve("https://conda.anaconda.org/conda-forge/win-64/" + path.name, path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {package}")
            with zipfile.ZipFile(path) as archive:
                member = next(name for name in archive.namelist() if name.startswith("pkg-"))
                with zstandard.ZstdDecompressor().stream_reader(archive.open(member)) as stream:
                    with tarfile.open(fileobj=stream, mode="r|") as files:
                        for item in files:
                            name = item.name.removeprefix("Lib/site-packages/")
                            if name == "Library/bin/zlib.dll":
                                name = "zlib.dll"
                            if name in ("pybullet.cp312-win_amd64.pyd", "zlib.dll") or (
                                name.startswith("pybullet_utils/") and name.endswith(".py")
                            ):
                                destination = (target / name).resolve()
                                destination.relative_to(target)
                                destination.parent.mkdir(exist_ok=True, parents=True)
                                destination.write_bytes(files.extractfile(item).read())
        sys.path.pop(0)
        target.rename(DEPS)


def main():
    if sys.platform == "win32":
        if sys.version_info[:2] != (3, 12):
            raise SystemExit("Use the project's Windows x64 Python 3.12 environment")
        install_physics()
    outputs = RUNS / ".safety-results"
    outputs.mkdir(exist_ok=True)
    report = outputs / "pytest.xml"
    targets = [TESTS / "fixes/test_run_paths.py", SAFETY, *sorted(RUNS.glob("replay_*/test_*.py"))]
    env = dict(os.environ, DOMIKNOWS_SAFETY_GPU2="1", DOMIKNOWS_LOG_DIR=str(outputs / "logs"),
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-rs", "--tb=short", "--import-mode=importlib",
        "-p", "no:cacheprovider", "--junitxml", str(report), *map(str, targets),
    ], cwd=ROOT, env=env)
    if result.returncode:
        return result.returncode
    cases = ET.parse(report).findall(".//testcase")
    remote = sum(c.find("./properties/property[@name='execution_host'][@value='gpu2']") is not None
                 for c in cases)
    print(f"Execution totals: {len(cases) - remote} local, {remote} on gpu2")
    if len(cases) - remote < 917 or remote < 4 or any(c.find("skipped") is not None for c in cases):
        raise SystemExit(f"Incomplete safety regression run. See {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
