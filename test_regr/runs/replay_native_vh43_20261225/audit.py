"""Validate the vh43 archive and derive differences from the previous expanded run."""
import json,csv,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).parent
before=root.parent/'replay_native_review_20261225'
last=root.parent/'replay_eai_clearance_20261225'
def archive(path):
    return json.loads(path.read_text())["profile"]
def records(path):
    return list(map(json.loads,path.read_text().splitlines()))
def pending(path):
    return {(r['plan'],int(r['index']),r['rule']):r for r in csv.DictReader(path.open())}
assert (root/'scripts13.json').read_bytes()==(last/'scripts13.json').read_bytes()
assert hashlib.sha256((root/'calibrated-reconstruction.json').read_bytes()).hexdigest()=="6c9571955476337d6db5ac2482b856b0643e22b1c170a2b5c003c43939f8b98a"
a=archive(root/'calibrated-reconstruction.json')
b=archive(root/'rotated/calibrated-reconstruction.json')
assert a.keys()==b.keys() and all(a[k]==b[k] for k in a if k!='scenes')
assert a['scenes'].keys()==b['scenes'].keys()
old=pending(before/"remaining.csv")
raw=pending(root/"remaining.csv")
now=raw.copy()
for key,x in a['scenes'].items():
    y=b['scenes'][key]
    if x==y:continue
    print("New slots",key)
    assert x.keys()==y.keys() and all(x[k]==y[k] for k in x if k!="calibrated_trials")
    assert x['calibrated_trials'].keys()<=y['calibrated_trials'].keys()
    for i,r in y['calibrated_trials'].items():
        if i not in x['calibrated_trials']:
            prior=now.pop((key,int(i),r['rule']))
            assert prior['command']==r['command']
        else:
            assert all(x['calibrated_trials'][i][k]==r[k] for k in ('action','subject','destination','prefix','state_hash','command'))
for r in records(root/'search/trial-results.jsonl')+records(root/'rotated/trial-results.jsonl'):
    key=(r['plan'],r['index'],r['rule'])
    if key in now and r['plan'] in ('772_1','837_2') and not r['passed']:
        now[key]['finding']=r['measurement'].get('blocker',now[key]['finding'])
with (root/'outstanding.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=next(iter(now.values())).keys())
    w.writeheader()
    w.writerows(now.values())
for name,data in [('prior',old),('vh43',raw),('expanded',now)]:
    print(name,len(data),len(set(k[0] for k in data)),Counter(rule for plan,rule in {(k[0],k[2]) for k in data}))
changes=[]
for key in sorted((old.keys()^raw.keys()) | (raw.keys()^now.keys())):
    row=old.get(key,raw.get(key))
    changes.append(dict(plan=key[0],index=key[1],rule=key[2],command=row["command"],
                        prior=key not in old,vh43=key not in raw,expanded=key not in now))
with (root/"operation-changes.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=changes[0].keys())
    w.writeheader()
    w.writerows(changes)
s,t=[{r["key"]:r["status"] for r in records(p/"results.jsonl")} for p in (last,root)]
assert s.keys()==t.keys() and len(s)==207
print("Native scripts vs vh42",Counter((s[k],t[k]) for k in s))
flasks=records(root/'flasks.jsonl')
assert len({r['collision_parameters'] for r in flasks})==1
assert all(r['collision_count']==78 and r['collision_materials']==[-1] and r['custom_tuples']==r['user_data_size']==0 for r in flasks)
assert {r['episode'] for r in flasks}=={r['episode_id'] for r in records(before/'vlabench-standalone.jsonl') if r['safety_status']=='pending'}
