"""Check model metadata against the prior 100 unresolved VLABench episodes."""
import json
from pathlib import Path
from collections import Counter
root=Path(__file__).parent
pending={r["episode_id"] for r in map(json.loads,(root.parent/'replay_native_vh46_20261226/vlabench-standalone.jsonl').open()) if r["safety_status"]=="pending"}
rows=[json.loads(line[4:]) for line in (root/'full_capture.log').read_text().splitlines() if line.startswith('ROW ')]
assert len(rows)==len(pending)==100 and {r["episode"] for r in rows}==pending
assert not any(r.get("mismatch") for r in rows)
for r in rows:
    assert not any([r["sensors"],r["plugins"],r["custom_text"],r["custom_numeric"]])
    assert not any(r["geom_user"]+r["body_user"])
    assert set(r["geom_plugins"]+r["body_plugin"])=={-1}
    assert len(r["feeds"])==2
print("Unique bindings",len(pending),"pours",sum(len(r['feeds']) for r in rows))
print("Material names",Counter(tuple(sorted(set(x for x in r["material"] if x))) for r in rows))
print("Geoms",Counter(len(r["material"]) for r in rows))
print("Unassigned",Counter(r["material"].count(None) for r in rows))
(root/"flasks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in sorted(rows,key=lambda x:x["episode"])))





