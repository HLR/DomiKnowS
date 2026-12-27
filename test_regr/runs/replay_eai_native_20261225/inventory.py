import json,collections
from pathlib import Path
root=Path(__file__).parent
records=json.loads((root/"igibson.json").read_text())
old=json.loads((root.parent/"test_regr/JointEmbodiedAgentInterface/transfer/safety/igibson_resets.json").read_text())["resets"]
jobs=json.loads((root/"jobs.json").read_text())
stats=collections.Counter()
for job in jobs:
    key=job["key"]
    r=records[key]["records"]
    states={x["articulation"]:x["opened"] for x in r if "articulation" in x}
    orig=old.get(key,{}).get("instances",{})
    for k,v in states.items():
        stats["new" if k not in orig else "agree" if orig[k]["opened"]==v else "conflict"]+=1
        if k not in orig:print("new",key[:24],k,v)
    if "receiver_open" in job["missing"]:
        targets={t for a,t in job["actions"] if a.endswith("_inside")}
        print("access",key[:22],{t:states.get(t) for t in targets})
    for x in r:
        if 'executed' in x:stats["applied" if x["executed"] else "failed"]+=1
        if "error" in x:stats["error"]+=1
    stats["seen_inside"]+=len({x["inside"][1] for x in r if "inside" in x})
print(stats)
