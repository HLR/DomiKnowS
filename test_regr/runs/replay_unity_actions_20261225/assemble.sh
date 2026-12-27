# Combine the last full attempt for each key, regardless of outcome.
# Before running, upload the current fixture_evidence.py and coverage_audit.py
# into vhActionsI as actions_probes.py and actions_coverage.py respectively.
set -euo pipefail
cd ~/experiments/eai_igibson_replay
mkdir vhActionsJ
cd vhActionsJ
cp -a ../vhActionsD/{*.py,*.cs,*.json,*.csv,*.tsv,*.unity,observation,domiknows,worker.sh,build.sh,rebuild_profiles.sh,calibration,batch,legacy.jsonl,attempts.jsonl,intervals.jsonl,approach.jsonl} .
ln -s ../vh34/deps deps
python3 - <<'PY'
from pathlib import Path
import json,shutil
root=Path("batch/virtualhome/reconstructed30")
keys=json.load(open("requested.json"))
assert len(keys)==38
stages={}
for stage in "DEFGI":
    source=Path("../vhActions"+stage)
    for k in json.load(open(source/"requested.json")):
        assert k in keys
        folder=source/root
        row=json.load(open(folder/(k+".json")))
        assert row["key"]==k and row["status"] in {"completed","unsuccessful","execution_error"}
        stages[k]=stage
assert set(stages)==set(keys)
for k,stage in stages.items():
    if stage=="D":continue
    folder=Path("../vhActions"+stage)/root
    dest=root/(k+".json")
    old=json.load(open(dest))
    for file in root.glob(k+".*"):file.unlink()
    for file in folder.glob(k+".*"):shutil.copy2(file,root/file.name)
    latest=json.load(open(dest))
    if latest["status"]=="unsuccessful" and "prefix_attempt" in old:
        # Diagnostic prefixes were run separately in D, never as full attempts.
        latest["prefix_attempt"]=old["prefix_attempt"]
        dest.write_text(json.dumps(latest))
Path("stages.json").write_text(json.dumps(stages,indent=2))
PY
for stage in D E F G I; do echo "vhActions$stage";cat ../vhActions$stage/build.log;done >build.log
cp ../vhActionsI/live_actions.py .
cp ../vhActionsI/actions_coverage.py coverage_audit.py
cp ../vhActionsI/actions_probes.py fixture_evidence.py
source ../activate.sh
export CUDA_VISIBLE_DEVICES=""
echo "rebuilding $$"
bash rebuild_profiles.sh --v14 >rebuild.log 2>&1 || { tail -20 rebuild.log;exit 1; }
echo BUILT
