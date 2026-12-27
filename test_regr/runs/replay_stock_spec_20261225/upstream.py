"""Public VLABench branch and issue search for additional stock declarations."""

import json
from pathlib import Path

import requests

API = "https://api.github.com"
PROJECT = "OpenMOSS/VLABench"


def get(path, **params):
    response = requests.get(f"{API}/{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def search():
    report = {"branches": {}, "issues": {}}
    for ref in get(f"repos/{PROJECT}/branches", per_page=100):
        sha = ref["commit"]["sha"]
        tree = get(f"repos/{PROJECT}/git/trees/{sha}", recursive=1)
        assert not tree["truncated"]
        paths = [
            entry["path"]
            for entry in tree["tree"]
            if any(t in entry["path"].lower() for t in ("flask", "chemistry", "specification", "material"))
        ]
        report["branches"][ref["name"]] = {"commit": sha, "paths": paths}
    for term in ("flask", "borosilicate", "wetted"):
        result = get("search/issues", q=f"repo:{PROJECT} {term} in:title,body,comments")
        assert not result["incomplete_results"]
        report["issues"][term] = result["total_count"]
    Path(__file__).with_name("upstream.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["issues"])
    print(sorted({p for r in report["branches"].values() for p in r["paths"]}))


if __name__ == "__main__":
    search()
