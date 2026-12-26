# Run on gpu2. Each stage owns its outputs. The two evidence baselines stay separate.
set -euo pipefail
cd ~/experiments/eai_igibson_replay
source activate.sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=$1
out=$2
shift 2
[[ "$out" =~ ^vhSelect[A-Za-z0-9]+$ ]]
[[ "$base" == vhActionsJ || "$base" == vh44 ]]
mkdir "$out"
cd "$out"
cp -a ../"$base"/{*.py,*.csv,*.tsv,*.unity,*.json,legacy.jsonl,calibration,domiknows,rebuild_profiles.sh} .
cp ../"$1"/parallel_replay.py domiknows/embodiedAgent/unity/
cp coverage_audit.py domiknows/embodiedAgent/unity/
cp ../"$1"/requested.json .
cp -a ../"$base"/observation .
python3 - <<'PY'
from pathlib import Path
p=Path("inventory.py")
s=p.read_text()
anchor='    installation["instrumentation"]='
assert s.count(anchor)==1
p.write_text(s.replace(anchor,'''    origins=json.load(open("stages.json"))
    installation["selection_stages"]=origins
    installation["selection_builds"]={s:{n:file_hash(Path("..")/s/"observation"/n) for n in installation["control_instrumentation"]} for s in sorted(set(origins.values()))}
'''+anchor))
PY
python3 - "$base" "$@" <<'PY'
import json,shutil,sys
from pathlib import Path
src=Path("..")/sys.argv[1]/"batch/virtualhome"
dst=Path("batch/virtualhome")
dst.mkdir(parents=True)
for path in src.iterdir():
    if path.name!="reconstructed30":(dst/path.name).symlink_to(path.resolve(),target_is_directory=path.is_dir())
folder=dst/"reconstructed30"
jobs=json.load(open("requested.json"))
assert len(set(jobs))==33
shutil.copytree(src/folder.name,folder,ignore=lambda root,names:[n for n in names if n.split('.')[0] in jobs or n.startswith("worker")])
origins={}
logs=[]
for stage in sys.argv[2:]:
    root=Path("..")/stage
    runs=json.load(open(root/"requested.json"))
    logs.append(stage+"\n"+(root/"build.log").read_text())
    for k in runs:
        result=json.load(open(root/dst/folder.name/(k+".json")))
        if result["status"]=="execution_error" and k in origins:
            print("Using last conclusive attempt",k,origins[k],result.get("message","")[:80])
            continue
        origins[k]=stage
assert set(origins)==set(jobs)
for k,stage in origins.items():
    source=Path("..")/stage/dst/folder.name
    row=json.load(open(source/(k+".json")))
    assert row["key"]==k and row["status"] in ("completed","unsuccessful")
    for p in source.glob(k+".*"):shutil.copy2(p,folder/p.name)
    if row["status"]=="unsuccessful":
        # D replayed diagnostic prefixes separately. They don't count as completions.
        prefix=Path("..")/sys.argv[2]/dst/folder.name
        first=json.load(open(prefix/(k+".json")))
        if "prefix_attempt" in first:
            row["prefix_attempt"]=first["prefix_attempt"]
            (folder/(k+".json")).write_text(json.dumps(row))
            for p in (prefix/"prefix").glob(k+".*"):shutil.copy2(p,folder/"prefix"/p.name)
Path("stages.json").write_text(json.dumps(origins,indent=2))
Path("build.log").write_text("\n".join(logs))
PY
echo "PID $$"
# Preserve the pinned profile code and run independent scene assays in parallel.
sed '/^# Some Bullet builds/,$d' rebuild_profiles.sh > inventory_only.sh
flag=--v14
if [[ "$base" == vh44 ]];then flag=--v18;fi
{
 bash inventory_only.sh "$flag"
 python -m domiknows.embodiedAgent.unity.parallel_replay coverage
 python -m domiknows.embodiedAgent.unity.validation_profiles .
 python -m domiknows.embodiedAgent.unity.parallel_replay trials
} >rebuild.log 2>&1
echo BUILT

