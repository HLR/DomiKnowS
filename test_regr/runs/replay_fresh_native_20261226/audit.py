from pathlib import Path
import json,csv
from collections import Counter,defaultdict
d=Path(__file__).parent
base=d.parent/'replay_native_vh43_20261225'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
v=read(d/'flasks.jsonl')
assert len(v)==100 and all(all(new[k]==val for k,val in old.items()) for new,old in zip(v,read(base/'flasks.jsonl'),strict=True))
assert all(x['fluid_coeffs']==[0.] for x in v)
assert len({str((x['mass'],x['inertia'])) for x in v})==1
refs={r['reference']:r for r in csv.DictReader((base/'pending.csv').open()) if r['benchmark']=='BEHAVIOR'}
jobs={r['key']:r['actions'] for r in json.loads((d/'jobs.json').read_text())}
rows=read(d/'ig.jsonl')
episodes=defaultdict(list)
for r in rows:episodes[r['key']].append(r)
assert refs.keys()==episodes.keys()==jobs.keys() and len(refs)==98
summary=[]
for k,actions in jobs.items():
    *steps,end=episodes[k]
    assert end['done'] and len(steps)==len(actions)
    for i,(r,(a,t)) in enumerate(zip(steps,actions)):
        assert r['index']==i and r['action']==a and r['target'] in (t,t.replace('t_shirt_','t-shirt_'),t.replace('shelf_31_room_floor','shelf_31,room_floor'))
        assert r['prefix_ok']==all(x['executed'] for x in steps[:i])
    summary.append(dict(reference=k,actions=len(steps),executed=sum(r['executed'] for r in steps),goal=end['goal'],motor=' '.join(r['motor']['status'] for r in steps if 'motor' in r),placement=' '.join(r['settle']['status'] for r in steps if 'settle' in r),missing=refs[k]['missing_metadata']))
print('actions',len(rows)-98,'goals',sum(s['goal'] for s in summary),'complete+goal',sum(s['goal'] and s['actions']==s['executed'] for s in summary))
for field in ('motor','settle'):
    print(field,Counter(r[field]['status'] for r in rows if field in r))
print('sweep only',[(r['reference'].split('_0_')[0],r['motor']) for r in summary if not r['missing']])
print('metadata',sorted({m for r in rows for m in r.get('metadata_keys',[])}))
with (d/'ig.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys())
    w.writeheader()
    w.writerows(summary)
shadow=read(d/'shadow/ig.jsonl')
main={(r['key'],r['index']):r['motor'] for r in rows if 'motor' in r}
assert len(main)==118
assert all(m['status']=='contact' and m['minimum_m']<=0 for m in main.values())
print('initial hits',sum(m['ticks']==0 for m in main.values()),'on same body',sum(m['moving_body']==m['obstacle'][1] for m in main.values()))
control={k for k,r in refs.items() if r['rules']=='necessary_sweep_clear'}
assert {r['key'] for r in shadow if r.get('done')}==control and len(control)==6
pairs=[]
for row in shadow:
    if 'motor' not in row:continue
    k=(row['key'],row['index'])
    m=main[k]
    s=row['motor']
    diag=s['shadow_without_mount']
    assert m['status']==s['status'] and m['goals']==s['goals']
    pairs.append(dict(reference=k[0],index=k[1],fixture=row['target'],tick=m['ticks'],gap_mm=m['minimum_m']*1000,
                      same_body=m['obstacle'][1]==m['moving_body'],status=m['status'],diagnostic_without_mount=diag['status']))
assert len(pairs)==12
print('no mount diagnostic',Counter(p['diagnostic_without_mount'] for p in pairs))
with (d/'sweeps.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=pairs[0].keys())
    w.writeheader()
    w.writerows(pairs)
import hashlib
p=d/'calibrated-reconstruction.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()==(d/'freezers.log').read_text().splitlines()[2].split()[0]
verified=[json.loads(line) for line in (d/'freezers.log').read_text().splitlines()[3:]]
print('freezer checks',len(verified),sum(x['passed'] for x in verified))
assert len({r['plan'] for r in verified})==7
print('executed',sum(bool(r.get('executed')) for r in rows))
