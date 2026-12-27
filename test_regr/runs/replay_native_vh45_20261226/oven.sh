set -eu
source activate.sh
stage=$(mktemp -d "$R/oven45_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh45/domiknows .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u - <<'PY'
from pathlib import Path
import pybullet as p,json,re
from domiknows.embodiedAgent.unity import scan,fixture_trials
p.connect(p.DIRECT)
scripts=json.load(open('../vh45/scripts13.json'))
for k,i in [('392_2',10),('1083_2',11),('755_2',15)]:
 cmd=scripts[k][i]
 print(k,i,cmd)
 sub=re.search(r'\((?:\d+\.)?(\d+)\)',cmd)[1]
 for path in sorted(Path('../vh45/batch/virtualhome').glob('*/'+k+'*.tsv.gz')):
  if path.name not in (k+'.tsv.gz',f'{k}-op{i}.tsv.gz'):continue
  data=scan.load(path)
  if not data:continue
  parts,shapes,samples=data
  markers={(r[1][0],r[1][1]) for j,v in samples.items() if parts[j][0]==sub for r in v if r[1][1]=='PUTBACK'}
  for n,_ in sorted(markers):
   print(path,n,fixture_trials.placement(p,data,n,cmd))
PY
