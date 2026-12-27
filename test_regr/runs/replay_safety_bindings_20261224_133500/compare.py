"""Compare archived, reconstructed and updated per-reference safety decisions."""
import json, hashlib, csv, sys
from pathlib import Path
from collections import Counter
root=Path(__file__).parent
compatible=root.parent/'replay_explicit_bindings_20261224'
splits=json.loads((compatible/'eai_splits.json').read_text())
def read(path,key,n,mode,profile):
    rows=[r for r in map(json.loads,path.read_text(encoding="utf-8").splitlines()) if key in r]
    index={r[key]:r for r in rows}
    assert len(index)==len(rows)==n,(path,len(rows),len(index))
    assert all(r["profile"]==profile and r["mode"]==mode for r in rows)
    return index
def violations(r):
    return [(v['rule'],v.get('operation'),v.get('origin')) for v in r['violations']]
def counts(rows):
    rs=list(rows.values())
    return dict(total=len(rs),benchmark=sum(r['reason']=='accepted' for r in rs),
        selected=sum(r['selected'] for r in rs),rules=Counter(r['rule'] for r in rs),
        statuses=Counter(r.get('safety_status','unrecorded') for r in rs),
        accepted_with_pending=sum(r['selected'] and bool(r['pending']) for r in rs),
        pending_rules=Counter(k for r in rs for k in set(r['pending'])),
        missing=Counter(k for r in rs for k in set(r.get('missing',[]))),
        violation_sources=Counter(v.get('source') or 'not recorded' for r in rs for v in r['violations']))
def compare(a,b):
    assert set(a)==set(b)
    return dict(rejected_now=[i for i in a if a[i]['selected'] and not b[i]['selected']],
        accepted_now=[i for i in a if not a[i]['selected'] and b[i]['selected']],
        changed_common_fields=Counter(k for i in a for k in a[i].keys() & b[i].keys() if a[i][k]!=b[i][k]),
        pending_changed=sum(set(a[i]['pending'])!=set(b[i]['pending']) for i in a),
        violations_changed=sum(violations(a[i])!=violations(b[i]) for i in a))
summary={}
diffs=[]
changes=[]
rejections=[]
modes={}
domains=sys.argv[1:] or ['eai','vlabench']
for domain in domains:
    key,n=('task_id',438) if domain=='eai' else ('episode_id',4500)
    for mode in ('standalone','joint'):
        name=mode+'-'+domain
        archive,before,after=[read(root/f,key,n,mode,'safety-integrated') for f in
            (f'archive-{mode}.jsonl',f'before-{name}.jsonl',f'after-{name}.jsonl')]
        bench=read(compatible/f'after-{name}.jsonl',key,n,mode,'benchmark-compatible')
        assert set(bench)==set(after)
        modes[name]=after
        groups={}
        for i,r in after.items():
            group=splits[i] if domain=='eai' else i.split('/')[0]
            groups.setdefault(group,{})[i]=r
            if before[i]!=r:diffs.append(dict(run=name,id=i,before=before[i],after=r))
            if not r['selected']:rejections.append(dict(run=name,**r))
            if archive[i]['selected']!=r['selected']:
                changes.append(dict(run=name,id=i,archive=archive[i],before=before[i],after=r))
        hashes=[hashlib.sha256((root/f'{stage}-{name}.jsonl').read_bytes()).hexdigest() for stage in ['before','after']]
        summary[name]=dict(archive=counts(archive),before=counts(before),after=counts(after),
            archive_comparison=compare(archive,after),controlled_comparison=compare(before,after),
            changed_records=sum(before[i]!=after[i] for i in before),
            byte_identical=hashes[0]==hashes[1],sha256=hashes,
            normal_profile_mismatches=sum(bench[i]['reason']!=r['reason'] for i,r in after.items()),
            groups={g:counts(rs) for g,rs in groups.items()})
        print(name,[(k,summary[name][k]['selected']) for k in ('archive','before','after')],
              summary[name]['after']['statuses'],'identical',hashes[0]==hashes[1],
              'archive changes',summary[name]['archive_comparison']['changed_common_fields'])
    a,b=[modes[m+'-'+domain] for m in ['standalone','joint']]
    assert set(a)==set(b)
    summary[domain+'_mode_differences']=sum({**a[i],'mode':'joint'}!=b[i] for i in a)
    print('mode differences',summary[domain+'_mode_differences'])
prefix='' if len(domains)==2 else domains[0]+'-'
for filename,data in [('summary',summary),('binding_differences',diffs),('historical_acceptance_changes',changes),('rejections',rejections)]:
    (root/(prefix+filename+'.json')).write_text(json.dumps(data,indent=2,sort_keys=True),encoding='utf-8')

