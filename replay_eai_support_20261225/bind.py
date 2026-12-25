"""Bind repeated physical-hand evidence to the unchanged BEHAVIOR scene."""
from pathlib import Path
import json,sys,math
from domiknows.embodiedAgent.instruments import reset_digest
from test_regr.JointEmbodiedAgentInterface.transfer.safety.igibson_capabilities import physical_grip

root=Path(__file__).parent
before=root.parent/"replay_eai_actuation_20261225"
catalog=json.loads((before/"complete.json").read_text())
traces=[]
for seed in (51,52,53):
    path=root/f"{sys.argv[1]}{seed}.log"
    records=[json.loads(line[8:]) for line in path.read_text().splitlines() if line.startswith("READING ")]
    trace,=[r for r in records if r.get("sensor")=="physical_hand"]
    entry=catalog[trace["key"]]
    assert entry["digest"]==reset_digest(entry["records"])
    assert trace["subject"]=="chaise_longue_1" and trace["action"]=="right_grasp"
    physical_grip(trace,entry["records"][0]["instances"])
    hold=trace["ticks"][480:]
    print(seed, "min lift",min(t[1][2] for t in hold),"min fingers",min(len(set(t[2])- {0}) for t in hold),
          "hold drift",max(math.dist(t[1],hold[0][1]) for t in hold),"extended",records[-1].get("extra"))
    traces.append(trace)
assert traces[0]==traces[1]==traces[2]
entry["records"].insert(-1,traces[0])
entry["digest"]=reset_digest(entry["records"])
(root/sys.argv[2]).write_text(json.dumps(catalog,indent=1))
