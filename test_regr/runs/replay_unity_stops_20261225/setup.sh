set -euo pipefail
export R=$HOME/experiments/eai_igibson_replay
cp -a ../vh39verify161/{*.py,*.sh,*.json,*.csv,*.tsv,*.unity,observation,domiknows} .
cp ../vh39/*.cs .
ln -s ../vh34/deps deps
python3 - <<'PY'
from pathlib import Path
import json,shutil
jobs=set(json.load(open("selected.json")))
src=Path("../vh39verify161/batch/virtualhome")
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
    assert old in text,old
    p.write_text(text.replace(old,new))
replace("worker.sh","$R/vh39verify161","$R/"+Path.cwd().name)
replace("worker.sh","-e VH_REFINED=1","-e VH_REFINED=1 -e VH_SHELF_VIEW=1")
replace("LiveCheckpoint.cs","if(best==null || agent.hasPath || !agent.updatePosition)yield break;", """if(best==null || !agent.updatePosition)yield break;
        if(agent.hasPath){
            if(!ShelfSensors || agent.pathPending || (!agent.isStopped && agent.velocity.sqrMagnitude>.0001f))yield break;
            agent.ResetPath();
        }""")
replace("build.sh","LiveCheckpoint.cs SweepProbe.cs","LiveCheckpoint.cs ShelfView.cs SweepProbe.cs")
replace("LiveCheckpoint.cs","if(deferred.Count>0 && Environment","FinishShelfGrab(line);\n        if(deferred.Count>0 && Environment")
replace("LiveCheckpoint.cs",'Audit("live-sight', 'if(!clear)clear=ShelfView(target,agent.transform.position,true);\n        Audit("live-sight')
replace("LiveCheckpoint.cs","!Visible(target,hit.position+Vector3.up*1.6f,-1))))continue;","!Visible(target,hit.position+Vector3.up*1.6f,-1))) && !ShelfView(target,hit.position,false))continue;")
if Path("margin").exists():
    replace("LiveCheckpoint.cs","if(length<cost){best=route;cost=length;}", """var near=Vector3.MoveTowards(hit.position,pts[pts.Length-2],.04f);
                if(!ShelfView(target,near,false) && !Visible(target,near+Vector3.up*1.35f,-1) &&
                   !Visible(target,near+Vector3.up*1.1f,-1) && !Visible(target,near+Vector3.up*1.6f,-1))length+=2f;
                if(length<cost){best=route;cost=length;}""")
    replace("LiveCheckpoint.cs","Mathf.Min(.015f,stop)","Mathf.Min(.002f,stop)")
    replace("LiveCheckpoint.cs","agent.stoppingDistance+.01f","agent.stoppingDistance+.002f")
PY
bash build.sh >build.log 2>&1 || { tail build.log; exit 1; }
seq 0 11 | xargs -P 8 -n1 bash -c 'bash worker.sh "$0" --v14'
echo FINISHED
if [[ -f margin ]]; then exit 0; fi
cp ../vh39/{legacy,attempts,intervals,approach}.jsonl .
cp -a ../vh39/calibration .
source ../activate.sh
bash rebuild_profiles.sh --v14 >rebuild.log 2>&1 || { tail rebuild.log; exit 1; }
echo BUILT
