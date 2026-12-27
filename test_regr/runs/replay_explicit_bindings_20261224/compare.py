"""Compare complete replay results by identifier, independent of file order."""
from collections import Counter
import json
from pathlib import Path
import hashlib
root=Path(__file__).parent
summary={}
split=json.loads((root/'eai_splits.json').read_text())
differences=[]
failures=[]
def read(path,key,n,mode):
    rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    result={r[key]:r for r in rows}
    assert len(result)==len(rows)==n,(path,len(rows),len(result))
    assert all(r["profile"]=="benchmark-compatible" and r["mode"]==mode for r in rows)
    return result
for domain,key,n in [('eai','task_id',438),('vlabench','episode_id',4500)]:
    outputs={}
    for mode in ('standalone','joint'):
        name=mode+'-'+domain
        before,after=[root/(stage+'-'+name+'.jsonl') for stage in ('before','after')]
        a,b=[read(f,key,n,mode) for f in (before,after)]
        assert set(a)==set(b),set(a)^set(b)
        outputs[mode]=b
        changed=[i for i in a if a[i]!=b[i]]
        differences.extend(dict(run=name,id=i,before=a[i],after=b[i]) for i in changed)
        failures.extend(dict(run=name,**r) for r in b.values() if r['reason']!='accepted')
        summary[name]=dict(total=n,before=Counter(r['reason'] for r in a.values()),
            after=Counter(r['reason'] for r in b.values()),changed_records=len(changed),
            regressions=sum(a[i]['reason']=='accepted' and b[i]['reason']!='accepted' for i in changed),
            gains=sum(a[i]['reason']!='accepted' and b[i]['reason']=='accepted' for i in changed),
            byte_identical=before.read_bytes()==after.read_bytes(),
            sha256=hashlib.sha256(after.read_bytes()).hexdigest())
        groups={}
        for i,row in b.items():
            group=split[i] if domain=='eai' else i.split('/')[0]
            groups.setdefault(group,Counter())[row['reason']]+=1
        summary[name]['groups']=groups
    a,b=outputs.values()
    assert set(a)==set(b)
    summary[domain+'_mode_differences']=sum(any(a[i].get(k)!=b[i].get(k)
        for k in ('reason','index','token')) for i in a)
for filename,obj in [('summary',summary),('differences',differences),('rejections',failures)]:
    (root/(filename+'.json')).write_text(json.dumps(obj,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
