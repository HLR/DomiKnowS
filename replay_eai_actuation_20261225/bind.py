from pathlib import Path
import hashlib,json
root=Path(__file__).parent
before=root.parent/"replay_eai_controller_20261225"
catalog=json.loads((before/"complete.json").read_text())
def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
for i,job in enumerate(json.loads((root/"cuts.json").read_text())):
    data=list(map(json.loads,(root/f"cut{i}.jsonl").read_text().splitlines()))
    assert data[-1]["done"] and all(r['key']==job['key'] for r in data)
    entry=catalog[job["key"]]
    records=entry["records"]
    assert entry["digest"]==digest(records)
    for r in data:
        if r.get("sensor")=="slicer":
            assert r["name"] in records[0]["instances"]
            records.insert(-1,r)
    entry["digest"]=digest(records)
(root/"complete.json").write_text(json.dumps(catalog,indent=1))
