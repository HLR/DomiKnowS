"""Refresh the portable service after building rdfsharp-ts with npm run build:service."""

import json
import sys
from pathlib import Path


def vendor(root):
    source = root / "service"
    files = {
        f: (source / f).read_text(encoding="utf8")
        for f in ("decision.cjs", "server.cjs")
    }
    target = Path(__file__).resolve().parents[1] / "domiknows/embodiedAgent"
    (target / "agent_studio/ui/owl.ts").write_bytes(
        (root / "src/reasoner/owlxml.ts").read_bytes()
    )
    (target / "rdfsharp.json").write_text(
        json.dumps(files, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    vendor(Path(sys.argv[1]))
