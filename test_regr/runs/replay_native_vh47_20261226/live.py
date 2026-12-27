from pathlib import Path
from collections import Counter
import csv,json,gzip,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from domiknows.embodiedAgent.unity.live_actions import verified_actions
from domiknows.embodiedAgent.unity.session import digest
d=Path(__file__).parent
records=[]
scenes=json.load(open(d/"final/calibrated-reconstruction.json"))["profile"]["scenes"]
for r in csv.DictReader(open(d/"interaction.csv")):
 k=r["plan"]
 p=d/"vh47"/k
 assert json.load(open(p.with_suffix(".json")))["key"]==k
 if r["vh47"]!="completed":continue
 repair=json.load(open(p.with_suffix(".repair.json")))
 drives=[s for s in repair["drives"] if " live-" in s]
 lines=p.with_suffix(".audit").read_text().splitlines()
 reset=digest(json.load(gzip.open(p.with_suffix(".graph.gz"))))
 records.append(dict(plan=k,new=r["vh46_with_retry"]!="completed",same_reset=reset==scenes[k]["geometry"],live=len(drives),ordered=verified_actions(drives,lines)))
print(Counter((r["new"],r["same_reset"],r["ordered"]) for r in records))
print("qualified",sum(r["ordered"] and r["same_reset"] and r["new"] for r in records))
with (d/"live.csv").open("w",newline="") as out:
 w=csv.DictWriter(out,fieldnames=records[0].keys())
 w.writeheader()
 w.writerows(records)

