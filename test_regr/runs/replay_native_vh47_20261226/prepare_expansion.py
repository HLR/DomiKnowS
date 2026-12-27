from pathlib import Path
d=Path(__file__).parent
before=d.parent/"replay_native_vh46_20261226"
base=(before/"combine.sh").read_text().replace("vh46cal","vh47cal").replace("combined46_","combined47_")
base=base[:base.index("tar -czf")].replace('build(".",plans)','if plans:build(".",plans)\nelse:Path("trial-results.jsonl").write_text("")')
base=base.replace("for i in {1..120}","for i in {1..260}").replace('test -f ../vh47cal/rebuild.done','test -f ../vh47cal/rebuild.done || test -f ../vh47cal/compare.done')
base+="""
cp trial-results.jsonl earlier.jsonl
unlink batch/virtualhome/basin
ln -s "$R/vh45/batch/virtualhome/basin" batch/virtualhome/basin
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
import json
s=json.load(open("calibrated-reconstruction.json"))["profile"]["scenes"]
if "8" not in s["429_2"].get("calibrated_trials",{}):
    build(".",["429_2"])
    r=json.loads(open("trial-results.jsonl").read())
    assert r['passed'] and r['measurement']['settled']==9
    with open("earlier.jsonl","a") as out: print(json.dumps(r),file=out)
PY
unlink batch/virtualhome/checkpoint
ln -s "$R/grips47_xbgnVP/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
"""
script=(d/"complete.sh").read_text()
script=script[script.index('unlink batch/virtualhome/isolated30'):].replace('cp ../final46_jLYWXk/calibrated-reconstruction.json .','')
script=script.replace('items.json','items.json').replace('vh46cal','vh47cal')
script=script.replace('op["sources"]=probe["operations"]["10"]["sources"]','''prior=op["sources"]
fresh=probe["operations"]["10"]["sources"]
assert not any(s["contact_samples"] for s in prior)
op["sources"]=[s for s in prior if s["source"]!="isolated30"]+[s for s in fresh if s["source"]=="isolated30"]''')
script=script.replace('release.tgz receipts','release.tgz earlier.jsonl receipts')
(d/"expand.sh").write_text(base+script)
(d/"expand.py").write_text((d/"complete.py").read_text().replace('complete.sh','expand.sh').replace('complete.tgz','expand.tgz').replace("d/'complete'","d/'expanded'").replace('range(650)','range(1500)'))
