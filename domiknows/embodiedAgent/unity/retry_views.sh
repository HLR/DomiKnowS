#!/usr/bin/env bash
# From an activated vh41 stage. Keep the primary results immutable.
set -euo pipefail
version=41
if [[ "${1:-}" == --v19 ]]; then version=45; fi
if [[ "${1:-}" == --v18 ]]; then version=44; fi
if [[ "${1:-}" == --v17 ]]; then version=43; fi
if [[ "${1:-}" == --v16 ]]; then version=42; fi
stage="$R/vh${version}retry"
export stage
mkdir -p "$stage"
cp *.cs *.py build.sh "$stage/"
ln -sfn "$stage/batch/virtualhome/isolated30" batch/virtualhome/retry
sed "s|/vh${version}\\\"|/vh${version}retry\\\"|;s/-e VH_ADAPTIVE=1/-e VH_ADAPTIVE=1 -e VH_RETRY_VIEW=1/" worker.sh >"$stage/worker.sh"
python - <<'PY'
import json
from pathlib import Path
jobs=[]
for folder in ("checkpoint","grip"):
    for job in json.load(open(folder+".json")):
        path=Path("batch/virtualhome")/folder/(job["label"]+".json")
        result=json.load(path.open())
        if result["status"]!="completed" and any(term in str(result.get("message","")).lower() for term in ("visibility","select object","line of sight")):
            jobs.append(job)
import os
(Path(os.environ["stage"])/"isolates.json").write_text(json.dumps(jobs))
PY
cd "$stage"
ln -sfn ../vh34/deps deps
bash build.sh >build.log 2>&1
seq 0 5 | xargs -P6 -I% bash worker.sh % "${1:---v15}" --isolated >retry.log 2>&1
# A lateral sensor can select a shorter approach that later occludes a grasp.
# Keep this replay separate from head-height view retries and live actions.
if [[ "$version" == 43 || "$version" == 44 || "$version" == 45 ]]; then
    cd "$R/vh${version}"
    export center="$R/vh${version}center"
    mkdir -p "$center"
    cp -a *.cs *.py observation "$center/"
    ln -sfn "$center/batch/virtualhome/isolated30" batch/virtualhome/center
    sed "s|/vh${version}\"|/vh${version}center\"|;s|VH_ACTIONS=1 VH_SHELF|VH_ACTIONS=0 VH_SHELF|g"  worker.sh >"$center/worker.sh"
    python - <<'PY'
import json
import os
from pathlib import Path
jobs=[]
for job in json.loads(Path("grip.json").read_text()):
    result=json.loads((Path("batch/virtualhome/grip")/(job["label"]+".json")).read_text())
    if result["status"]!="completed" and "visibility" in str(result.get("message","")).lower():
        jobs.append(job)
(Path(os.environ["center"])/"isolates.json").write_text(json.dumps(jobs))
PY
    cd "$center"
    seq 0 5 | xargs -P6 -I% bash worker.sh % "$1" --isolated >center.log 2>&1
fi
