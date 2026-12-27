from pathlib import Path
import collections,csv,json
root=Path(__file__).parent
before=root.parent/'replay_eai_support_20261225'
native=root.parent/'replay_eai_actuation_20261225'
def load(path):
    return list(map(json.loads,path.read_text().splitlines()))
def trials(path):
    rows=load(path/'trial-results.jsonl')
    t={(r['plan'],r['index'],r['rule']):r for r in rows}
    assert len(rows)==len(t)
    return t
def scripts(path):
    rows=load(path/'results.jsonl')
    by={r['key']:r['status'] for r in rows}
    assert len(rows)==len(by)==207
    return by
a,b=trials(before),trials(root)
s,t=scripts(native),scripts(root)
assert s.keys()==t.keys() and (native/'scripts13.json').read_bytes()==(root/'scripts13.json').read_bytes()
print("Scripts",collections.Counter((s[k],t[k]) for k in s))
print("Trials",len(a),len(b))
changes=[]
for key in sorted(a.keys()|b.keys()):
    old,new=a.get(key,{}),b.get(key,{})
    if old and new:
        assert all(old[f]==new[f] for f in ('prefix','state_hash','action','subject','destination','command')),key
    if old.get('passed')!=new.get('passed'):
        changes.append(dict(plan=key[0],index=key[1],rule=key[2],before=old.get('passed'),after=new.get('passed'),command=(new or old)['command'],reason=new.get('reason')))
print("Trial changes",collections.Counter((c["before"],c["after"]) for c in changes))
(root/'operation-changes.json').write_text(json.dumps(changes,indent=2))
(root/'script-changes.json').write_text(json.dumps({k:[s[k],t[k]] for k in s if s[k]!=t[k]},indent=2))
for c in changes:
    if c['before'] or c['after']:print(c['plan'],c['index'],c['command'],c['before'],c['after'])
if (root/'comparison.json').exists():
    baseline={r["task_id"]:r for r in load(before/'current-standalone.jsonl')}
    now={r["task_id"]:r for r in load(root/'current-standalone.jsonl')}
    assert baseline.keys()==now.keys()
    for k,r in now.items():
        prev=baseline[k]
        if not k[0].isdigit():assert r==prev,k
        assert prev['policy']==r['policy']
        if r['safety_status']!=prev['safety_status']:print(k,prev['safety_status'],r['safety_status'])
    print("New missing fields",[(k,sorted(set(r["missing"])-set(baseline[k]["missing"]))) for k,r in now.items() if set(r['missing'])-set(baseline[k]['missing'])])
    print("Remaining",collections.Counter(p for r in now.values() for p in r["pending"]))
    remaining=[]
    for r in csv.DictReader((before/"unity-outstanding.csv").open()):
        key=r["plan"],int(r["index"]),r["rule"]
        if b.get(key,{}).get("passed"):
            continue
        if key in b and key not in a:
            assert b[key]["measurement"]["endpoint"] is False
            r.update(finding="Did not reach endpoint",source=b[key]["source"])
        remaining.append(r)
    assert {(r["plan"],r["rule"]) for r in remaining}=={
        (k,rule) for k,r in now.items() if k[0].isdigit() for rule in r["pending"]}
    native_pending=list(csv.DictReader((root/'remaining.csv').open()))
    def operations(rows):
        return collections.Counter((r['plan'],r['index'],r['rule']) for r in rows)
    assert operations(native_pending)==operations(remaining)
    print("Matched outstanding Unity operations",len(native_pending))
