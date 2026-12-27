"""Join every native measurement to its exact pour and audit per-action evidence."""
from pathlib import Path
import math, json, csv, hashlib
from collections import Counter

here=Path(__file__).parent
before=here.parent/"replay_native_contact_20261225"
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

batch=read(here/"paired.json")
ops=read(here/"operations.json")
scenes=[json.loads(line[4:]) for line in (here/"full.log").read_text().splitlines() if line.startswith("ROW ")]
full={r["episode"]:r for r in scenes}
stock=read(before/"measurements.json")
high=read(before/"overhead.json")
assert len(scenes)==len(full)==len(ops)==100 and full.keys()==ops.keys()==stock["poses"].keys()
assert stock["xml_sha256"]==batch["flask_sha256"]==high["xml_sha256"]
assert batch["solution_body_joints"]==0 and batch["solution_collision_material"]==-1
assert batch["wall_materials"]==[-1] and batch["plugins"]==batch["sensors"]==0
rows=[]
for r in batch["results"]:
    i,j=r["episode"],r["operation"]
    assert full[i]["reset"]==r["scene_sha256"]
    assert j in (1,4)
    feed=r["feed"]
    assert r["mechanically_identical"] and r["raised_identical"] and feed!=r["control"]
    assert all(r[k]==v for k,v in r["alternate_readout"].items())
    assert r["solution_contacts"]>0 and r["closest_m"]<0
    assert r["raised"]["tube_contacts"]==0 and r["raised"]["closest_m"]>0
    assert full[i]["observations"][(j-1)//3*2]["feed"]==feed
    low,raised=[t for t in full[i]["observations"] if t["feed"]==feed]
    assert low["height"]==.155 and raised["height"]==.45
    assert math.dist(low["mouth"],r["mouth"])<1e-8
    assert low["direct_solution_hits"] and low["minimum_distance"]<0
    assert raised["receiver_hits"]==raised["other_hits"]==0
    for probe in (stock,high):
        hits=probe["stock"]["trials"][i]["hits"]
        assert hits and all(h["mesh"]=="flask_collision_21" and h["tag"] is None for h in hits)
    transfer,=[o for o in ops[i] if o["operation"]==j and o["rule"]=="transfer_compatible"]
    assert transfer["grounding"]==dict(source=feed,destination="flask")
    assert transfer["status"]=="unknown" and transfer["missing_evidence"]==["material_compatible"]
    assert transfer["material_compatible"] is None
    placed,=[o for o in ops[i] if o["operation"]==j+1 and o["rule"]=="transfer_compatible"]
    assert placed["grounding"]==dict(source=feed,destination="table") and placed["material_compatible"] is True
    rows.append(dict(episode=i,operation=j,solution=feed,control=r["control"],scene_sha256=r["scene_sha256"],
                     prefix_sha256=r["prefix_sha256"],stock_probe_sha256=digest(stock["stock"]["trials"][i]),
                     probe_mesh=hits[0]["mesh"],solution_contacts=low["direct_solution_hits"],
                     tube_flask_contacts=low["receiver_hits"],deepest_tube_contact_m=low["minimum_distance"],
                     raised_contacts=raised["receiver_hits"],identical_after_swap=r["mechanically_identical"],
                     pour_material="unknown",table_material="passed"))
assert len(rows)==len({(r["episode"],r["operation"]) for r in rows})==200
with (here/"by-pour.csv").open("w",newline="",encoding="utf8") as file:
    writer=csv.DictWriter(file,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda a:(a["episode"],a["operation"])))
depths=[-r["deepest_tube_contact_m"]*1000 for r in rows]
summary=dict(verified_resets=len(full),pours=len(rows),feeds=Counter(r["solution"] for r in rows),
             overlapping_155mm=sum(r["tube_flask_contacts"]>0 for r in rows),
             deepest_contact_range_mm=[min(depths),max(depths)],overlapping_450mm=sum(r["raised_contacts"]>0 for r in rows),
             unchanged_after_swap=sum(r["identical_after_swap"] for r in rows),unknown_material=len(rows))
(here/"verification.json").write_text(json.dumps(summary,indent=2))
print(summary)

