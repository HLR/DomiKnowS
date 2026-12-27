set -eu
source activate.sh
cd vh47_pending_mmm5cU
pwd
python - <<'PY'
import json,tarfile,hashlib
from pathlib import Path
ids=[r['key'] for r in json.load(open("jobs.json"))]
assert len(ids)==len(set(ids))==41
root=Path("batch/virtualhome/reconstructed30")
with tarfile.open('capture.tgz','w:gz') as t:
 for k in ids:
    result=json.load(open(root/(k+'.json')))
    assert result['key']==k
    print(k,result['status'])
    for ext in ('.json','.audit','.repair.json','.graph.gz'):
        p=root/(k+ext)
        if p.exists():t.add(p,arcname=p.name)
 t.add('jobs.json')
PY
sha256sum capture.tgz

