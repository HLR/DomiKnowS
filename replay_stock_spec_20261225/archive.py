"""Verify the official archive identity and inspect all stock flask entries."""

import hashlib
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REPO = "jirufengyu/VLABench_assets"
REV = "9723a6b75cba70cd368c97a9ab17399a191deaff"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/obj.zip"
# Google Drive files.get on the upstream downloader's asset_id.
DRIVE = {
    "id": "1ldEMZua2OzXHJTYTCP0IGVU1aFYBCMu-",
    "size": 4987960728,
    "sha256": "fe6898041563af6cda61d22604c01c24136d1669e02dd8de199c8e6251311f8c",
    "modified": "2024-12-24T14:32:41.000Z",
}


def block(start, stop):
    with requests.get(
        URL, headers={"Range": f"bytes={start}-{stop - 1}"}, stream=True, timeout=60
    ) as response:
        assert response.status_code == 206, response.status_code
        assert response.headers["Content-Range"] == f"bytes {start}-{stop - 1}/{DRIVE['size']}"
        return response.content


def inspect():
    tree = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}", timeout=30).json()
    (obj,) = [r for r in tree if r["path"] == "obj.zip"]
    assert obj["lfs"]["oid"] == DRIVE["sha256"] and obj["size"] == DRIVE["size"]
    end = block(DRIVE["size"] - 65536, DRIVE["size"])
    offset = struct.unpack_from("<Q", end, len(end) - 50)[0]
    with zipfile.ZipFile(io.BytesIO(block(offset, DRIVE["size"]))) as archive:
        files = [f for f in archive.infolist() if not f.is_dir()]
        candidates = [
            f.filename for f in files if "flask" in f.filename.lower() and "/tube/flask/" not in f.filename
        ]
        docs = [
            f.filename
            for f in files
            if f.filename.lower().endswith(
                (".pdf", ".csv", ".xlsx", ".md", ".txt", ".json", ".yaml", ".docx")
            )
        ]
        flask = [f for f in files if "/tube/flask/" in f.filename]
    hashes = {}
    documents = {}
    for f, raw in entries(offset, flask):
        name = Path(f.filename).name
        assert name not in hashes
        hashes[name] = hashlib.sha256(raw).hexdigest()
    for f, raw in entries(offset, [f for f in files if f.filename in docs]):
        content = raw.decode("utf8").lower()
        terms = (
            "glass",
            "flask",
            "material",
            "coating",
            "lining",
            "borosilicate",
            "concentration",
            "temperature",
            "duration",
            "mol/l",
            "%",
            "烧瓶",
            "材料",
            "材质",
            "玻璃",
            "涂层",
            "浓度",
            "温度",
            "时间",
        )
        documents[f.filename] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "mentions": [key for key in terms if key in content],
        }
        if documents[f.filename]["mentions"]:
            print(ascii(documents[f.filename]["mentions"]))
    verify(hashes, candidates, documents, obj)


def entries(offset, flask):
    first = min(f.header_offset for f in flask)
    last = max(f.header_offset + f.compress_size + 512 for f in flask)
    assert last - first < 32_000_000
    data = block(offset + first, offset + last)
    for f in flask:
        p = f.header_offset - first
        assert data[p : p + 4] == b"PK\x03\x04"
        n, x = struct.unpack_from("<HH", data, p + 26)
        assert data[p + 30 : p + 30 + n].decode() == f.filename
        p += 30 + n + x
        compressed = data[p : p + f.compress_size]
        raw = zlib.decompress(compressed, -15) if f.compress_type == 8 else compressed
        assert len(raw) == f.file_size and zlib.crc32(raw) == f.CRC
        yield f, raw


def verify(hashes, candidates, docs, obj):
    native = json.loads((HERE.parent / "replay_native_flask_20261225/asset-review.json").read_text())
    source = json.loads((HERE.parent / "replay_flask_source_20261225/provenance.json").read_text())
    assert hashes == {
        **native["mesh_sha256"],
        "flask.xml": native["sha256"],
        "material.mtl": source["files"]["material.mtl"]["sha256"],
    }
    print(
        len(hashes),
        "matching asset files,",
        len(candidates),
        "other flask paths,",
        len(docs),
        "document candidates",
    )
    result = {
        "drive": DRIVE,
        "mirror": URL,
        "lfs": obj["lfs"],
        "hashes": hashes,
        "other_flask_paths": candidates,
        "documents": docs,
    }
    (HERE / "release.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    inspect()
