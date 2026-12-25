#!/usr/bin/env bash
# From an activated vh41 stage. Keep the primary results immutable.
set -euo pipefail
stage="$R/vh41retry"
mkdir -p "$stage"
cp *.cs *.py build.sh "$stage/"
ln -sfn "$stage/batch/virtualhome/isolated30" batch/virtualhome/retry
sed 's|stage="$R/vh41"|stage="$R/vh41retry"|;s/-e VH_ADAPTIVE=1/-e VH_ADAPTIVE=1 -e VH_RETRY_VIEW=1/' worker.sh >"$stage/worker.sh"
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
Path("../vh41retry/isolates.json").write_text(json.dumps(jobs))
PY
cd "$stage"
ln -sfn ../vh34/deps deps
bash build.sh >build.log 2>&1
seq 0 5 | xargs -P6 -I% bash worker.sh % --v15 --isolated >retry.log 2>&1
