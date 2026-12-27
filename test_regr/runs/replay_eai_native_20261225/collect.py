from pathlib import Path
import hashlib,json,subprocess,re,sys
from collections import defaultdict, Counter
root=Path(__file__).parent
stage=(root/"stage.txt").read_text()
assert re.fullmatch("observations_20261225_[0-9]+",stage)
records=defaultdict(list)
raw=subprocess.check_output(["ssh","-o","BatchMode=yes","gpu2","cat experiments/eai_igibson_replay/"+stage+"/*.jsonl"])
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
for row in map(json.loads,raw.splitlines()):records[row["key"]].append(row)
jobs=json.loads((root/"jobs.json").read_text())
scenes=dict(map(json.loads,(root.parent/"test_regr/EmbodiedAgentInterface/scenes/initial.jsonl").open(encoding="utf8")))
entries={}
hands=json.loads((root/"hands.json").read_text())
assert len(hands)==12 and len({h["key"] for h in hands})==12
for sample in hands:
    records[sample["key"]].insert(-1,dict(sample,sensor="assisted_grasp"))
for job in jobs:
    key=job["key"]
    rows=records[key]
    if not rows or not rows[-1].get("done"):
        print("Incomplete",key)
        continue
    assert len([r for r in rows if r.get("done")])==1
    entries[key]=dict(key=key,engine="igibson",modified=False,reset=digest(scenes[key]),records=rows,digest=digest(rows))
print(len(entries),Counter(k for e in entries.values() for r in e["records"] for k in ("articulation","inside","error","executed") if k in r))
if "test" not in sys.argv:assert len(entries)==98
(root/"native.json").write_text(json.dumps(entries,indent=1))
