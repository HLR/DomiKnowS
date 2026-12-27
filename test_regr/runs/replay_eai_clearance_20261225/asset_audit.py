from pathlib import Path
import collections,json,csv
root=Path(__file__).parent
records=[r for r in map(json.loads,(root/'inventory.jsonl').open()) if 'name' in r]
assert len(set(r["key"] for r in records))==92
print("Native instances",len(records),"with model",sum(bool(r['model']) for r in records))
print("Metadata",collections.Counter(k for r in records for k in r['metadata']))
print("Matching properties",collections.Counter(k for r in records for k in r['values']))
print("Object states",sorted(set(k for r in records for k in r['states'])))
print("Files",collections.Counter(f for r in records for f in r['files']).most_common(10))
lookup={(r['key'],r['name']):r for r in records}
assert len(lookup)==len(records)
def labels(key,name):
    r=lookup.get((key,name),{})
    groups=r.get("material_groups",{})
    return sorted({label for byid in groups.values() for choices in byid.values() for label in choices})
with (root/'transfer-assets.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['task','index','action','held','target','held_render_groups','target_render_groups'])
    for r in map(json.loads,(root.parent/'replay_eai_followup_20261225'/'mechanics.jsonl').open()):
        if '_place_' not in r.get('action',''):continue
        k=r['key']
        out.writerow([k,r['index'],r['action'],r.get('held'),r['target'],' '.join(labels(k,r.get('held'))),' '.join(labels(k,r['target']))])
ops=[r for r in map(json.loads,(root/'alternatives.jsonl').open()) if 'motor' in r]
assert len(ops)==12 and all(r['prefix_ok'] for r in ops)
probes=[m for r in ops for m in r['motor']['candidates']]
print("Single joint",len(probes),sum(r['satisfies_open_state'] for r in probes),collections.Counter((r['ticks'],r['status']) for r in probes),max(r['minimum_m'] for r in probes))
