"""Content-addressed, deterministic worktree snapshots for the scheduler."""

import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .worker import digest

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "studio-manifest.txt"
SUFFIXES = {
    ".py",
    ".jsonl",
    ".cs",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".txt",
    ".csv",
    ".ttl",
    ".owl",
    ".j2",
    ".tsx",
    ".css",
    ".html",
}


def source_paths():
    if MANIFEST.is_file():
        return MANIFEST.read_text(encoding="utf-8").splitlines()
    return (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "-co",
                "--exclude-standard",
                "--",
                "domiknows",
                "test_regr/embodied_runtime.py",
                "test_regr/common_backbone.py",
                "test_regr/embodied_rule_revision.py",
                "test_regr/generation",
                "test_regr/__init__.py",
                "test_regr/EmbodiedAgentInterface",
                "test_regr/VLABenchAgentInterface",
                "test_regr/JointEmbodiedAgentInterface",
                "pyproject.toml",
                "requirements*.txt",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )


def candidates():
    for name in sorted(set(source_paths()) - {""}):
        if ".." in Path(name).parts or Path(name).anchor:
            raise ValueError(f"Invalid source path: {name}")
        f = ROOT / name
        if f.suffix not in SUFFIXES or any(
            p in name.lower().split("/")
            for p in (
                "results",
                "checkpoints",
                "node_modules",
                "dist",
                ".venv",
                "logs",
                "datasets",
                "data",
            )
        ):
            continue
        if any(
            s in f.name.lower()
            for s in (
                "credential",
                "secret",
                "password",
                "api_key",
                ".env",
                "token.json",
            )
        ):
            continue
        if (
            f.is_file()
            and not f.is_symlink()
            and f.resolve() == f.absolute()
            and f.stat().st_size < 16000000
        ):
            yield name


def snapshot(store, exclude=()):
    store.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=store, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with zipfile.ZipFile(path, "w") as archive:
            for name in candidates():
                if name in exclude:
                    continue
                data = (ROOT / name).read_bytes()
                if b"PRIVATE " + b"KEY-----" in data:
                    raise ValueError(f"Private key detected in {name}")
                archive.writestr(
                    zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED
                )
        key = digest(path)
        target = store / (key + ".zip")
        if not target.exists():
            os.replace(path, target)
        if MANIFEST.is_file():
            return key, "package-" + key
        return key, subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    finally:
        path.unlink(missing_ok=True)
