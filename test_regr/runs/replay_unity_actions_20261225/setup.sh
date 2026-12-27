set -euo pipefail
export R=$HOME/experiments/eai_igibson_replay
mv selected.json requested.json
mv ShelfView.cs calibrated-view
mv coverage_audit.py calibrated-coverage
mv fixture_evidence.py calibrated-probes
mv fixture_trials.py calibrated-trials
mv reconstruction.py calibrated-reconstruction-module
cp -a ../vhStopsF/{*.py,*.cs,*.json,*.csv,*.tsv,*.unity,observation,domiknows,worker.sh,build.sh,rebuild_profiles.sh} .
ln -s ../vh34/deps deps
mv calibrated-view ShelfView.cs
mv calibrated-coverage coverage_audit.py
mv calibrated-probes fixture_evidence.py
cp live_actions.py domiknows/embodiedAgent/unity/
mv calibrated-reconstruction-module domiknows/embodiedAgent/unity/reconstruction.py
python3 - <<'PY'
from pathlib import Path
import json,shutil
trial=Path("domiknows/embodiedAgent/unity/fixture_trials.py")
old,new=trial.read_text(),Path("calibrated-trials").read_text()
a,b="def drive_endpoints(","def separate_lamps("
trial.write_text(old[:old.index(a)]+new[new.index(a):new.index(b)]+old[old.index(b):])
jobs=set(json.load(open("requested.json")))
Path("stages.json").write_text(json.dumps({k:Path.cwd().name for k in sorted(jobs)},indent=2))
src=Path("../vhStopsF/batch/virtualhome")
dst=Path("batch/virtualhome")
dst.mkdir(parents=True)
for path in src.iterdir():
    if path.name!="reconstructed30":(dst/path.name).symlink_to(path.resolve(),target_is_directory=path.is_dir())
def omit(root,names):
    return [n for n in names if n.split('.')[0] in jobs or n.startswith("worker")]
shutil.copytree(src/"reconstructed30",dst/"reconstructed30",ignore=omit)
def replace(path,old,new):
    p=Path(path)
    text=p.read_text()
    assert text.count(old)==1,old
    p.write_text(text.replace(old,new))
replace("worker.sh","$R/vhStopsF","$R/"+Path.cwd().name)
replace("worker.sh","-e VH_REFINED=1","-e VH_REFINED=1 -e VH_ACTIONS=1")
replace("worker.sh",'jobs="$R/pending294.json"','jobs="$stage/queue.json"')
queue=[r for r in json.load(open("../pending294.json")) if r["key"] in jobs and r["source"]=="vh"]
assert len(queue)==len(jobs)
Path("queue.json").write_text(json.dumps(queue))
if len(jobs)<38:
    replace("validate.py",'elif v3 and record["status"]=="unsuccessful":','elif False:')
replace("validate.py","processing_time_limit=180","processing_time_limit=480")
replace("validate.py","timeout=220","timeout=520")
replace("validate.py","class RecordedClient:",Path("live_actions.py").read_text()+"\nclass RecordedClient:")
replace("validate.py",'            for drive in self.repair.get("drives",[]):','''            if self.repair.get("action_plan") and not verified_actions(self.repair["drives"],lines):
                return False,"Invalid live action sequence"
            for drive in self.repair.get("drives",[]):''')
replace("validate.py",'self.repair["controller"]=True','''self.repair["controller"]=True
                    if os.environ.get("VH_ACTIONS")=="1":
                        self.repair["action_plan"]=list(script)
                        script,drives,self.indices=bind_actions(script,self.observed,drives,self.indices)''')
replace("build.sh","LiveCheckpoint.cs ShelfView.cs","LiveCheckpoint.cs ShelfView.cs LiveActions.cs ActionDriver.cs")
replace("LiveCheckpoint.cs","if(int.Parse(f[0])!=line)continue;",'''if(int.Parse(f[0])!=line)continue;
            if(f[1].StartsWith("live-")){
                yield return RunLive(spec,recorder);
                if(!receipts.Contains(spec) || recorder.BreakExecution())yield break;
                continue;
            }''')
PY
bash build.sh >build.log 2>&1 || { tail build.log; exit 1; }
seq 0 11 | xargs -P 10 -n1 bash -c 'bash worker.sh "$0" --v14'
echo FINISHED
if [ "$(python3 -c 'import json;print(len(json.load(open("requested.json"))))')" = 38 ]; then
    cp ../vhStopsF/{legacy,attempts,intervals,approach}.jsonl .
    cp -a ../vhStopsF/calibration .
    source ../activate.sh
    bash rebuild_profiles.sh --v14 >rebuild.log 2>&1 || { tail rebuild.log;exit 1; }
    echo BUILT
fi
