import csv,json
from collections import Counter
from pathlib import Path
d=Path(__file__).parent
before=d.parent/"replay_native_vh45_20261226"
def results(path):
    rows=list(map(json.loads,path.open()))
    assert len(rows)==len({r['key'] for r in rows})==207
    return {r['key']:r for r in rows}
old=results(before/'raw/results.jsonl')
pending={r['plan'] for r in csv.DictReader(open(before/'outstanding.csv'))}
new=results(d/'vh46cal/results.jsonl')
assert new.keys()==old.keys()
targeted={k:json.load(open(d/'capture'/f'{k}.json')) for k in pending}
assert len(targeted)==43
for name,source in [('vh45',old),('targeted',targeted),('vh46',new)]:
    print(name,Counter(r['status'] for r in source.values()),Counter(source[k]['status'] for k in pending))
    print("changed",[(k,r['status']) for k,r in source.items() if old[k]['status']!=r['status']])
with (d/'unity.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['plan','vh45','targeted','vh46','reason'])
    for k in sorted(old):
        writer.writerow([k,old[k]['status'],targeted.get(k,{}).get('status'),new[k]['status'],new[k].get('message')])
def scenes(path):
    data=json.load(open(path/'calibrated-reconstruction.json'))
    rows=data['profile']['scenes']
    return {(k,i):r for k,s in rows.items() for i,r in s.get('calibrated_trials',{}).items()}
a=scenes(d/'raw')
b=scenes(d/'vh46cal')
print("lost",a.keys()-b.keys(),"gained",b.keys()-a.keys())
print("changed resets",[(k,i) for k,i in a.keys()&b.keys() if a[k,i]['reset']!=b[k,i]['reset']])
