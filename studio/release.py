"""Build matching registry artifacts from the repository root without publishing."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import zipfile

from run import REQUIREMENTS, UI, UI_ASSETS, prepare_ui

OUTPUT = Path("studio/dist").resolve()
SOURCES = [
    "domiknows",
    "test_regr/__init__.py",
    "test_regr/common_backbone.py",
    "test_regr/embodied_runtime.py",
    "test_regr/embodied_rule_revision.py",
    "test_regr/generation",
    "test_regr/EmbodiedAgentInterface",
    "test_regr/VLABenchAgentInterface",
    "test_regr/JointEmbodiedAgentInterface",
]


def files():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *SOURCES])
    required = {
        "domiknows/embodiedAgent/" + f
        for f in (
            "world_model.py",
            "operations.py",
            "selection.py",
            "reasoning.py",
            "rdfsharp.json",
            "world.json",
            "agent_studio/instances.py",
        )
    }
    for name in sorted(set(tracked.decode().split("\0")) | required):
        path = Path(name)
        if (
            not name
            or path.is_symlink()
            or set(path.parts)
            & {"results", "checkpoints", "datasets", "test", "tests", "logs"}
        ):
            continue
        if path.name.startswith("test_") or path.name == "conftest.py":
            continue
        if (
            name in required
            or path.suffix in {".py", ".yaml", ".owl", ".cs"}
            or (
                name.startswith("test_regr/EmbodiedAgentInterface/scenes/")
                and path.suffix == ".json"
            )
        ):
            yield name


def bundle(target):
    dependencies = tomllib.loads(Path("pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    sources = list(files())
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(name, name)
        for name in UI_ASSETS:
            archive.write(UI / "dist" / name)
        archive.writestr("studio-manifest.txt", "\n".join(sources))
        archive.writestr(
            "studio-requirements.txt",
            "\n".join(dependencies) + "\n" + REQUIREMENTS.read_text(),
        )


def main():
    prepare_ui(True)
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        package = stage / "embodied_agent_studio"
        package.mkdir()
        bundle(package / "runtime.zip")
        shutil.copy("studio/standalone.py", package / "__init__.py")
        shutil.copy("studio/run.cjs", stage)
        shutil.copy("studio/README.md", stage)
        meta = json.loads(Path("studio/package.json").read_text())
        meta.pop("private")
        meta["files"] = [
            "run.cjs",
            "embodied_agent_studio/__init__.py",
            "embodied_agent_studio/runtime.zip",
        ]
        (stage / "package.json").write_text(json.dumps(meta))
        (stage / "pyproject.toml").write_text(
            f"""
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "{meta["name"]}"
version = "{meta["version"]}"
description = "Local web IDE for DomiKnowS embodied agents"
requires-python = ">=3.10"
readme = "README.md"

[project.scripts]
embodied-agent-studio = "embodied_agent_studio:main"

[tool.setuptools.package-data]
embodied_agent_studio = ["runtime.zip"]
"""
        )
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", OUTPUT], cwd=stage, check=True
        )
        subprocess.run(
            [
                shutil.which("npm.cmd") or shutil.which("npm"),
                "pack",
                "--pack-destination",
                OUTPUT,
            ],
            cwd=stage,
            check=True,
        )


if __name__ == "__main__":
    main()
