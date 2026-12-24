"""Restore only independently identified assets to a disposable Unity reset."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from .session import digest


def restore(client, graph, manifest, directory, *, trusted_digest):
    if digest(manifest) != trusted_digest or manifest["graph_sha256"] != digest(graph):
        raise ValueError("Wrong original scene or asset manifest")
    root = Path(directory).resolve(strict=True)
    nodes = {str(n["id"]): n for n in graph["nodes"]}
    rows = manifest["instances"]
    if not rows or len(nodes) != len(graph["nodes"]) or nodes.keys() != rows.keys():
        raise ValueError("Incomplete reset")
    bundles = {}
    for key, row in rows.items():
        if (row["class_name"] != nodes[key]["class_name"] or
                not all(row.get(f) for f in ("asset_id", "collider_id", "transform", "entity"))):
            raise ValueError("Unbound scene instance")
        name = row["bundle"]
        path = (root / name).resolve(strict=True)
        if root not in path.parents or not path.is_file():
            raise ValueError("Invalid bundle path")
        if name not in bundles:
            bundles[name] = path.read_bytes()
        if sha256(bundles[name]).hexdigest() != row["sha256"]:
            raise ValueError("Wrong asset bundle")
    # No partial installation in the live player. Validate the clone before returning it.
    clone = client.restore_clone(deepcopy(graph), deepcopy(rows), bundles)
    try:
        if clone.export_manifest() != rows or digest(clone.logical_graph()) != manifest["graph_sha256"]:
            raise ValueError("Physical or logical reset mismatch")
    except Exception:
        clone.close()
        raise
    return clone
