set -eu
source activate.sh
stage=$(mktemp -d "$R/receipts46_XXXXXX")
cd "$stage"
pwd
python - <<'PY'
from pathlib import Path
import json,tarfile,hashlib
v=Path('../vh46cal/batch/virtualhome')
scenes=json.load(open('../final46_jLYWXk/calibrated-reconstruction.json'))['profile']['scenes']
with tarfile.open('receipts.tgz','w:gz') as tar:
 for k,i,src in [('327_2',6,'counterturn'),('826_1',9,'outward'),('397_1',6,'face'),('594_2',4,'meter')]:
    base=v/src/f'{k}-op{i}'
    r=scenes[k]['calibrated_trials'][str(i)]
    for ext,field in [('.audit','audit'),('.tsv.gz','trace')]:
        assert hashlib.sha256(base.with_suffix(ext).read_bytes()).hexdigest()==r[field],k
    print(k,i,src,flush=True)
    for ext in ('.audit','.tsv.gz','.graph.gz','.repair.json','.ftaa_script.txt','.json'):
        p=base.with_suffix(ext)
        tar.add(p,arcname=src+'/'+p.name)
    tar.add(v/'inputs'/(k+'.json'),arcname='inputs/'+k+'.json')
PY
sha256sum receipts.tgz
