from pathlib import Path
import csv,json,sys
from collections import Counter
d=Path(__file__).parent
before=d.parent/"replay_native_vh46_20261226"
def results(path):
    rows=list(map(json.loads,path.open()))
    assert len(rows)==len({r['key'] for r in rows})==207
    return {r['key']:r for r in rows}
old=results(before/'vh46cal/results.jsonl')
old['341_1']=json.load(open(before/'shelf/341_1.json'))
pending={r['plan'] for r in csv.DictReader(open(before/'outstanding.csv'))}
targeted={k:json.load(open(d/'capture'/f'{k}.json')) for k in pending}
assert len(targeted)==41 and all(r['key']==k for k,r in targeted.items())
new=results(d/sys.argv[1]/'results.jsonl') if len(sys.argv)>1 else {**old,**targeted}
for name,source in [('vh46 plus retry',old),('targeted',targeted),('vh47',new)]:
    print(name,Counter(r['status'] for r in source.values()),Counter(source[k]['status'] for k in pending))
    print("changed",[(k,r['status']) for k,r in source.items() if old[k]['status']!=r['status']])
with (d/'unity.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['plan','vh46_with_retry','targeted','vh47','reason'])
    for k in sorted(old):
        writer.writerow([k,old[k]['status'],targeted.get(k,{}).get('status'),new[k]['status'],new[k].get('message')])
