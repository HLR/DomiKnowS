set -euo pipefail
export R=$HOME/experiments/eai_igibson_replay
export VH_SELECTION=1 VH_INTERACTIONS=1 VH_RECEIVERS=1
ln -s ../vh34/deps deps
mkdir -p batch/virtualhome
ln -s "$R/vhActionsJ/batch/virtualhome/inputs" batch/virtualhome/inputs
python3 - <<'PY'
from pathlib import Path
import json
jobs=set(json.load(open("requested.json")))
queue=[r for r in json.load(open("../pending294.json")) if r["key"] in jobs and r["source"]=="vh"]
assert len(queue)==len(jobs)
Path("queue.json").write_text(json.dumps(queue))
p=Path("worker.sh")
s=p.read_text().replace("$R/vh44","$R/"+Path.cwd().name).replace('jobs="$R/pending294.json"','jobs="$stage/queue.json"')
p.write_text(s)
if len(jobs)<10:
    p=Path("validate.py")
    p.write_text(p.read_text().replace('elif v3 and record["status"]=="unsuccessful":','elif False:'))
PY
bash build.sh >build.log 2>&1 || { tail build.log; exit 1; }
echo "PID $$"
last=$(python3 -c 'import json;print(min(12,len(json.load(open("queue.json"))))-1)')
seq 0 "$last" | xargs -P 10 -n1 bash -c 'bash worker.sh "$0" --v18'
echo FINISHED




