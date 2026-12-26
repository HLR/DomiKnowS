import csv,json,hashlib,sys
from pathlib import Path
from collections import Counter
d=Path(__file__).parent
sys.path.insert(0,str(d.resolve().parent))
before=d.parent/"replay_native_vh44_20261226"
def table(path):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    data={(x["plan"],x["index"],x["rule"]):x for x in rows}
    assert len(rows)==len(data)
    return data
assert (d/"raw/scripts13.json").read_bytes()==(before/"raw/scripts13.json").read_bytes()
a=table(before/"outstanding.csv")
b=table(d/"raw/remaining.csv")
ops=table(d/"raw/operations.csv")
assert len(a)==121 and len(ops)==457 and (a.keys()|b.keys()) <= ops.keys()
for k,x in a.items():
    assert x["command"]==ops[k]["command"]
cup=("26_1","9","transfer_compatible")
assert cup in b and b[cup]["command"]==ops[cup]["command"]
profile=json.loads((d/"release/calibrated-reconstruction.json").read_text())["profile"]
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid,evaluate
for k in (cup,):
    scene=profile["scenes"][k[0]]
    r=scene["calibrated_trials"][k[1]]
    assert valid(r,scene) and evaluate(r) and r["command"]==ops[k]["command"]
    del b[k]
    ops[k].update(calibrated="passed",trial_passed="True")
print("reopened",b.keys()-a.keys())
print("pending",len(b),len({k[0] for k in b}),Counter(k[2] for k in b))
def write(path,rows):
    with path.open("w", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
write(d/"outstanding.csv",list(b.values()))
write(d/"changes.csv",[ops[k] for k in sorted(a.keys()-b.keys())])
for k in sorted(a.keys()-b.keys()):
    print(k[:2],ops[k]["command"])
    assert ops[k]["calibrated"]=="passed"
