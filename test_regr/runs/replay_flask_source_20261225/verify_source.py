"""Summarize measured signatures and identify inconclusive records."""
from pathlib import Path
import json
d=Path(__file__).parent
mesh=json.loads((d/"meshes.json").read_text())
native=json.loads((d.parent/"replay_native_flask_20261225/asset-review.json").read_text())
archive=json.loads((d/"provenance.json").read_text())
assert archive["files"]["flask.xml"]["sha256"]==native["sha256"]
for i,m in enumerate(mesh):
    key=f"flask_{i}.obj"
    assert archive["files"][key]["sha256"]==m["sha256"]==native["mesh_sha256"][key]
faces=sum(m["faces"] for m in mesh)
vertices=sum(m["vertices"] for m in mesh)
logs=(d/"expanded.log").read_text().splitlines()
assert not any("error" in s for s in logs)
assert len({s.split()[1] for s in logs})==160
rows={x["uid"]:x for x in map(json.loads,(d/"expanded.jsonl").read_text().splitlines())}
checked=list(map(json.loads,(d/"verified.jsonl").read_text().splitlines()))
assert len(checked)==len(set(x["uid"] for x in checked))==312
assert not any("error" in x for x in checked)
summary=dict(archive_matches=True,total_faces=faces,total_vertices=vertices,
    catalog_entries=int(logs[-1].split()[0]),catalog_shards=len(logs),
    same_assembly_face_count=sum(x["faces"]==faces for x in rows.values()),
    same_assembly_vertex_count=sum(x["vertices"]==vertices for x in rows.values()),
    selected_glb_metadata=len(checked),
    same_vessel_primitive_count=sum(mesh[2]["faces"] in x["same_counts"] for x in checked),
    same_all_visual_labels=sum(len(x["same_labels"])==3 for x in checked),
    same_support_face_counts=[rows[x["uid"]]["name"] for x in checked if set(x["same_counts"]) & {1292,16256}],
    candidate=archive["possible_component"],
    conclusion="Creator and wetted material unverified. No new compatibility ratings.")
(d/"findings.json").write_text(json.dumps(summary,indent=2))
print(summary)

