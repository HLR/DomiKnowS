from pathlib import Path
import json,csv,zipfile
from collections import Counter
v=Path.cwd()
w=v.parent/'vh34'
prof=json.load(open(v/'calibrated-reconstruction.json'))
def by(path):
 rows=list(map(json.loads,path.open()))
 checks={}
 for row in rows:
  for c in row['checks']:
   key=(row['plan'],c['operation'],c['rule'])
   assert checks.setdefault(key,c['status'])==c['status']
 return checks
before=by(w.parent/'vh46cal/replay/standalone.jsonl')
after=by(v/'replay/standalone.jsonl')
assert after==by(v/'replay/joint.jsonl') and before.keys()==after.keys()
rows=list(map(json.loads,(v/'trial-results.jsonl').open()))
qualified={(a['plan'],a['index'],a['rule']) for a in rows if a['passed']}
changes={x for x in after if after[x]!=before[x]}
print(Counter(before.values()),Counter(after.values()),len(changes),len(qualified))
with (v/'operations.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['plan','index','rule','command','baseline','calibrated','trial_passed'])
 scripts=json.loads((v/'scripts13.json').read_text())
 for k,i,r in sorted(after):
  wr.writerow([k,i,r,scripts[k][i],before[k,i,r],after[k,i,r],(k,i,r) in qualified])
print(Counter(x[2] for x in after if after[x]=='unknown'))

new=v/'replay/explicit'
def pending(path):
 return {(r['plan'],r['rule']) for r in csv.DictReader(path.open(encoding='utf-8-sig')) if r['calibrated-reconstruction']=='True'}
old=pending(w.parent/'vh46cal/replay/explicit/checks.csv');now=pending(new/'checks.csv')
print('lost',now-old,'gained',Counter(x[1] for x in old-now))

for mode in ['standalone','joint']:
 for scope in ['original-benchmark','calibrated-reconstruction']:
  n=scope+'-'+mode+'.jsonl'
  def ids(path):return {r['task_id'] for r in map(json.loads,path.open()) if r['selected']}
  assert ids(w.parent/'vh46cal/replay/explicit'/n)==ids(new/n)

for mode in ('standalone','joint'):
 for scope in ('original-benchmark','calibrated-reconstruction'):
  name=scope+'-'+mode+'.jsonl'
  def accepted(path):return {r['task_id'] for r in map(json.loads,path.open()) if r['reason']=='accepted'}
  assert accepted(new/name)==accepted(w.parent/'vh46cal/replay/explicit'/name)
print('resolved',sorted(old-now))
print('remaining operations',Counter(rule for (k,i,rule),s in after.items() if s=='unknown'))
print("sha",json.loads((v/'calibrated-reconstruction.json').read_text())["sha256"])
assets={(r['plan'],r['index']):r for r in map(json.loads,open('asset-trials.jsonl'))}
attempts={(r['plan'],r['index']):r for r in rows}
with (v/'remaining.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['plan','index','rule','command','source','finding'])
 findings=Counter()
 for (k,i,rule),status in sorted(after.items()):
  if status!='unknown': continue
  r=attempts.get((k,i),{})
  t=r.get('measurement') or {}
  finding=r.get('reason') or t.get('blocker')
  if not r:finding='No qualifying trajectory'
  if r.get('rule')=='necessary_sweep_clear' and any(a.get('contact_samples') for a in prof['profile']['scenes'][k]['probe']['operations'][str(i)]['sources']):finding='Recorded skin contact'
  elif not finding and 'avatar_clear' in t and t.get('dynamic')!=len(t.get("carried",[])):finding="Unbound moving article"
  elif not finding and 'avatar_clear' in t and any(x['screen']!='bounded' for x in t.get("carried",[])):finding="Carried article overlap"
  elif not finding and 'avatar_clear' in t and any(a.get('peaks') for a in t['tracks']):finding="Fixture or external geometry overlap"
  elif not finding and 'avatar_clear' in t:
   finding=', '.join([key for key in ('endpoint','complete','avatar_clear','trace_bound','inventory') if not t.get(key)]+(['layout'] if not t.get("layout") and 'dishwasher' in scripts[k][i] else [])) or 'Sweep geometry or other evidence'
  elif not finding:finding='Receiver or measurement incomplete'
  if finding.startswith('[Errno'):
   recording=v/'batch/virtualhome'/str(r.get('source'))/f'{k}-op{i}.json'
   job=json.loads(recording.read_text()) if recording.exists() else {}
   finding='Missing grasp trace: '+str(job.get('message') or job.get('status') or 'no recording').splitlines()[0][:145]
  if finding=='No qualifying trajectory':
   for src in ['contact','wash','sequence','predecessor','extra']:
    recording=v/'batch/virtualhome'/src/f'{k}-op{i}.json'
    if not recording.exists(): continue
    job=json.loads(recording.read_text())
    if job.get('message') and job.get('status')!='completed':
     finding+=': '+job['message'].splitlines()[0][:145]
     break
  contact=v/'batch/virtualhome/contact'/f'{k}-op{i}.json'
  if contact.exists():
   job=json.loads(contact.read_text())
   meta=contact.with_suffix('.repair.json')
   if job.get('status')=='completed' and meta.exists() and not r.get("passed"):
    binding=json.loads(meta.read_text())
    original=binding.get('before_routes',[])
    actual=binding.get('native_commands',[])
    if sum(c.startswith('[PUTOBJBACK]') for c in actual)>sum(c.startswith('[PUTOBJBACK]') for c in original):
     finding="Controller introduced extra object returns; logical occupancy not verified"
    elif '<headset>' in scripts[k][i] and '<glasses>' in str(actual):
     finding="Eyewear proxy cannot certify headset fit"
   elif job.get("message") and (not r or not r.get("measurement")):
    finding="Controller: "+job['message'].splitlines()[0][:130]
  if k and r.get("cookware_trial",{}).get("settled")==9:
   finding="Oven support settled in nine trials; unverified cookware and heat compatibility"
  extra=assets.get((k,i),{})
  if extra.get("surface",{}).get("crossing_frames"):finding="Lid and housing mesh intersection"
  elif extra.get("missing_switch"):finding+="; missing native switch"
  elif extra.get("endpoint") and not extra.get("metered"):finding="Metered release failed: "+extra["endpoint"][-1].split("\t")[3]
  if r.get("textile_blocker"):finding+="; layered trial: "+r["textile_blocker"]
  if '<mail>' in scripts[k][i]:
   rejected=v/'batch/virtualhome/folded'/f'{k}-op{i}.json'
   if rejected.exists() and json.loads(rejected.read_text()).get('message'):
    finding=json.loads(rejected.read_text())['message'].splitlines()[0]
  findings[finding]+=1
  wr.writerow([k,i,rule,scripts[k][i],r.get("source",""),finding])
 print(findings)

totals=json.loads((new/'totals.json').read_text())
cal=totals['calibrated-reconstruction']
strict=totals['original-benchmark']
prof=json.loads((v/'calibrated-reconstruction.json').read_text())
summary=Counter((x["unity"],bool(x["calibrated-reconstruction_pending"])) for x in csv.DictReader(open(new/'plans.csv')))
print(summary, str(cal)[:380],str(strict)[:160])
slots=[(r["plan"],r["index"],r["measurement"]["route"],r["measurement"]["extension_deg"],r["measurement"]["settled"],r["measurement"]["occupants"]) for r in rows if r["passed"] and r["measurement"].get("slot")]
print(len(slots), "slots")
print('new',Counter((key[2],before[key],after[key]) for key in changes))


assert len(after)==457
assert len(now)==cal['vh_pending_pairs']
assert len({k for k,r in now})==cal['vh_pending_plans']
assert {(k,r) for (k,i,r),state in after.items() if state=='unknown'}==now
assert set(before)==set(after)

print('slots',[(a,b,c) for a,b,c,*_ in slots if (a,b,"transfer_compatible") in changes])

print("op changes", sorted(changes))
print("execution", totals["unity"])
with open('pending-pairs.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['plan','rule','indices','operations'])
 for plan,rule in sorted(now):
  indices=sorted(i for (k,i,r),status in after.items() if k==plan and r==rule and status=='unknown')
  wr.writerow([plan,rule," ".join(map(str,indices)),len(indices)])
for scope in ['original-benchmark','calibrated-reconstruction']:
 def decisions(mode):
  return {r['task_id']:(r['reason'],r['selected']) for r in map(json.loads,(new/(scope+'-'+mode+'.jsonl')).open())}
 assert decisions('standalone')==decisions('joint') and len(decisions('standalone'))==438
print('confirmed both profiles')
for mode in ['standalone','joint']:
 for scope in ['original-benchmark','calibrated-reconstruction']:
  n=scope+'-'+mode+'.jsonl'
  assert len(list(map(json.loads,(new/n).open())))==438
assert sum(totals['unity'].values())==207
assert not totals['unity'].get('execution_error')
with zipfile.ZipFile(v/'vh47cal-evidence.zip','w',zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
 for name in ['pending-pairs.csv','scripts13.json','results.jsonl','calibrated-reconstruction.json','original-benchmark.json','trial-results.jsonl','coverage.jsonl','angles.jsonl','remaining.csv','operations.csv','physics-tests.log','gpu-tests.log','replay/standalone.jsonl','replay/joint.jsonl','compare.log','pipeline.log','rebuild.log','pipeline47.sh','asset-trials.jsonl','insert-trials.jsonl','batch/virtualhome/route-selection.json','report47.py','build.log']:
  z.write(name)
 for p in (v/'replay/explicit').glob('*'):
  if p.is_file():z.write(p,p.relative_to(v))
 for p in (v/'batch/virtualhome/reconstructed30').glob('*.audit'):
  z.write(p,p.relative_to(v))
 for source in ['meter','face','held','wash','leftstep','rightstep','inward','outward','contact','mail','folded','wideclock','wideturn','counterturn','clockwise','basin','basin5','selected','textiles','detail','sequence','reach','predecessor','pregrip','wrist']:
  for p in (v/'batch/virtualhome'/source).glob('*.audit'):z.write(p,p.relative_to(v))
with zipfile.ZipFile(v/'vh47cal-evidence.zip') as z:assert z.testzip() is None
