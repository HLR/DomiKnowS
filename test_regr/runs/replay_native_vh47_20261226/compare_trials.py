from pathlib import Path
import json,csv,sys
d=Path(__file__).parent
before=d.parent/"replay_native_vh46_20261226"
def scenes(p):
 return json.load(open(p/"calibrated-reconstruction.json"))["profile"]["scenes"]
def trial(s):
 return {(k,i) for k,v in s.items() for i in v.get("calibrated_trials",{})}
a=scenes(d/'targeted/final')
b=scenes(d/sys.argv[1])
print("reset changes",[k for k in a if b[k]["geometry"]!=a[k]["geometry"]])
print("lost",sorted(trial(a)-trial(b)))
print("new",sorted(trial(b)-trial(a)))
print("changed scenes",sum(b[k]!=a[k] for k in a))
for k,i in sorted(trial(b)-trial(a)):
 r=b[k]["calibrated_trials"][i]
 print(k,i,r["source"],r["command"])
