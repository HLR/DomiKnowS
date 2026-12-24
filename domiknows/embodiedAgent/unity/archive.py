"""Bind the installed legacy player to its archive. Never infer object ratings."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import json
import sys
if __package__:
    from .inventory import file_hash, digest
else:
    from inventory import file_hash, digest


def verify_archive(legacy, catalog):
    """Check all independent inventory entries against both installed and archived bytes."""
    directory = "exec_linux_07_01_Data"
    required = {"globalgamemanagers", "globalgamemanagers.assets", "resources.assets"}
    required.update("level"+str(i) for i in range(7))
    required.update("sharedassets"+str(i)+".assets" for i in range(7))
    if len(catalog)!=len(required) or {r["file"] for r in catalog}!=required:
        raise ValueError("Incomplete legacy asset inventory")
    hashes = {}
    counts = Counter()
    with ZipFile(legacy/"linux_sim.zip") as archive:
        for record in catalog:
            name = record["file"]
            key = directory+"/"+name
            if archive.namelist().count(key)!=1:
                raise ValueError("Missing or duplicate archived asset")
            h = sha256()
            with archive.open(key) as stream:
                for block in iter(lambda:stream.read(1<<20), b""):
                    h.update(block)
            if h.hexdigest()!=record["sha256"] or h.hexdigest()!=file_hash(legacy/key):
                raise ValueError("Asset mismatch "+name)
            hashes[name] = h.hexdigest()
            counts.update(record["counts"])
    return dict(hashes=hashes, counts=dict(counts), catalog_sha256=digest(catalog),
                diagnostic_only=True)


def attach(snapshot, assets):
    manifest = snapshot["manifest"]
    if (digest(manifest)!=snapshot["sha256"] or assets.get("diagnostic_only") is not True
            or manifest.get("diagnostic_only") is not True):
        raise ValueError("Invalid asset binding")
    for name in ("level0", "resources.assets", "globalgamemanagers", "sharedassets0.assets"):
        if not assets["hashes"].get(name) or assets["hashes"][name]!=manifest["installation"][name]:
            raise ValueError("Asset from a different installation")
    installation = dict(manifest["installation"], archive=assets)
    payload = dict(manifest, installation=installation)
    return dict(manifest=payload, sha256=digest(payload))


if __name__=="__main__":
    with open(sys.argv[2]) as source:
        catalog = [json.loads(line) for line in source]
    print(json.dumps(attach(json.loads(Path(sys.argv[3]).read_text()),
                            verify_archive(Path(sys.argv[1]),catalog))))
