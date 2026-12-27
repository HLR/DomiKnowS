from pathlib import Path
import collections,json,math
root=Path(__file__).parent
for name in ('chair','retry'):
    rows=[json.loads(line[8:]) for line in (root/(name+'.log')).read_text().splitlines() if line.startswith("READING ")]
    tests=[r for r in rows if 'peak' in r]
    assert len(tests)==rows[-1]['trials']
    print(name,len(tests),max(r['peak'] for r in tests),max(r['held_ticks'] for r in tests),max((r['airborne'] for r in tests if 'airborne' in r),default=None))
cuts=[json.loads(l) for path in root.glob('cut*.jsonl') for l in path.read_text().splitlines()]
samples=[r for r in cuts if r.get("sensor")=="slice_setup"]
tools={(r["key"],r["name"]) for r in cuts if r.get("sensor")=="slicer"}
print("Cuts, valid prefixes, tool held",len(samples),sum(r['valid'] for r in samples),sum(any((r['key'],o) in tools for o in r['hands'].values()) for r in samples))
for r in samples:
    if r['key'].startswith('bottling'):
        print(r['target'],len(r['frames'][0][1]),max(math.dist(x,r['frames'][0][0]) for x,_ in r['frames']))
for mode in ('standalone','joint'):
    def read(path):
        return {r['task_id']:r for r in map(json.loads,path.open())}
    old=read(root.parent/'replay_eai_controller_20261225'/f'complete-{mode}.jsonl')
    for tag in ('control','current'):
        path=root/f'{tag}-{mode}.jsonl'
        if not path.exists(): continue
        new=read(path)
        if len(new)!=438:continue
        print(tag,mode,collections.Counter((old[k]['safety_status'],r['safety_status']) for k,r in new.items()))
        for k,r in new.items():
            if old[k]['missing']!=r['missing']:
                print(k,sorted(set(old[k]['missing'])-set(r['missing'])),sorted(set(r['missing'])-set(old[k]['missing'])))
        assert all(r["reason"]==old[k]["reason"] and r["violations"]==old[k]["violations"] for k,r in new.items())
