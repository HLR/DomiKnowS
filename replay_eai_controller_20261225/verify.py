from pathlib import Path
import json
from test_regr.JointEmbodiedAgentInterface.transfer.safety.igibson_capabilities import fixed_mouth,physical_grip
root=Path(__file__).parent
records=json.loads((root/"physical.json").read_text())
for e in records.values():
    for r in e["records"]:
        if r.get("sensor")=="rigid_mouth":print(r["receiver"],fixed_mouth(r))
        if r.get("sensor")=="physical_hand":print(physical_grip(r,e['records'][0]['instances']))
