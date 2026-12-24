"""Version dataset directories and copy verified archives between workers."""

import os
import tempfile
import zipfile
from pathlib import Path

from .worker import digest


def build_dataset(source, store):
    root = Path(source).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Select a dataset directory")
    store.mkdir(exist_ok=True, parents=True)
    if store.resolve().is_relative_to(root):
        raise ValueError("Store must be outside the dataset")
    with tempfile.NamedTemporaryFile(dir=store, delete=False) as f:
        temp = Path(f.name)
    try:
        count = 0
        with zipfile.ZipFile(temp, "w", allowZip64=True) as z:
            for path in sorted(root.rglob("*")):
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError("Refusing dataset links")
                if not path.is_file():
                    continue
                rel = path.relative_to(root)
                if any(p.startswith(".") for p in rel.parts) or path.suffix.lower() in (
                    ".pem",
                    ".key",
                    ".pfx",
                ):
                    raise ValueError(f"Remove private files before import: {rel}")
                z.write(path, rel.as_posix())
                count += 1
        if not count:
            raise ValueError("Empty dataset")
        key = digest(temp)
        target = store / (key + ".zip")
        if not target.exists():
            temp.replace(target)
        return {"version": key, "count": count, "bytes": target.stat().st_size}
    finally:
        temp.unlink(missing_ok=True)


def bind_dataset(job):
    if not job.get("dataset"):
        return
    root = Path("data").resolve()
    for sample in job["samples"]:
        for name, value in list(sample.items()):
            if isinstance(value, str) and value.startswith("dataset:/"):
                target = (root / value[9:]).resolve(strict=True)
                if not target.is_relative_to(root):
                    raise ValueError("Invalid dataset member")
                sample[name] = str(target)
    job["args"] = [v.replace("dataset:/", str(root) + os.sep) for v in job["args"]]
