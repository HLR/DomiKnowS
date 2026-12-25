from pathlib import Path
import json,hashlib
root=Path(__file__).parent
records=json.loads((root.parent/"replay_eai_followup_20261225/native.json").read_text())
def insert(row):
    e=records[row["key"]]
    e["records"].insert(-1,row)
    e["digest"]=hashlib.sha256(json.dumps(e["records"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
for row in map(json.loads,(root/"mouth.jsonl").open()):
    if row.get("witness"):
        insert(dict(row,sensor="rigid_mouth"))
trials=[]
for i in range(3):
    trials.extend(json.loads(l.split("READING ")[1]) for l in (root/f"liftB{i}.log").read_text(errors="ignore").splitlines() if "physical_hand" in l)
assert len(trials)==3 and trials[0]==trials[1]==trials[2]
insert(trials[0])
for line in (root/"sockRecord.log").read_text(errors="ignore").splitlines():
    if "rigid_mouth" in line:
        insert(json.loads(line.split("READING ")[1]))
(root/"physical.json").write_text(json.dumps(records,indent=1))
for line in (root/"pot.log").read_text(errors="ignore").splitlines():
    if "witness" in line and "READING " in line:
        reading=json.loads(line.split("READING ")[1])
        assert reading["receiver"]=="teapot_0" and reading["witness"]
        insert(dict(reading,sensor="rigid_mouth"))
(root/"complete.json").write_text(json.dumps(records,indent=1))
