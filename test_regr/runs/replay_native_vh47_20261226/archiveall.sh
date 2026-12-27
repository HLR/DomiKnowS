set -eu
source activate.sh
cd vh47_all_Sx6Bab
pwd
python - <<'PY'
import json,tarfile,hashlib
from pathlib import Path
ids=[r['key'] for r in json.load(open("jobs.json"))]
assert len(ids)==len(set(ids))==207
root=Path("batch/virtualhome/reconstructed30")
for k in ids:
    assert (root/(k+".json")).is_file(),k
with Path('results.jsonl').open('w') as stream:
    for k in ids:
        print(json.dumps(json.load(open(root/(k+".json")))),file=stream)
with tarfile.open('capture.tgz','w:gz') as t:
 for k in ids:
    result=json.load(open(root/(k+'.json')))
    assert result['key']==k
    print(k,result['status'])
    for ext in ('.json','.audit','.repair.json','.graph.gz'):
        p=root/(k+ext)
        if p.exists():t.add(p,arcname=p.name)
 t.add('jobs.json')
 t.add('results.jsonl')
 for f in ['worker.sh','selection_routes.py','validate.py']:t.add(f)
PY
sha256sum capture.tgz


