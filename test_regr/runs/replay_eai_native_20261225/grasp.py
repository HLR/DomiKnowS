from pathlib import Path
import subprocess,shlex,json
root=Path(__file__).parent
ids=[r["task_id"] for r in map(json.loads,(root/"final-original-benchmark-standalone.jsonl").open()) if "target_supports_action" in r["missing"]]
assert len(ids)==12
stage=(root/"stage.txt").read_text()
src=(root.parent/"domiknows/embodiedAgent/instruments.py").read_text().split("def placement_distance")[0]
src+="""
import sys
from behavior_eval.transition_model.eval_env import EvalEnv
key="""+repr(ids)+"""[int(sys.argv[1])]
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
try:
    print("SAMPLE",json.dumps(dict(key=key,instances=assisted_grasps(env.simulator,env.obj_name_to_obj))),flush=True)
finally:env.simulator.disconnect()
"""
cmd=f"""cd ~/experiments/eai_igibson_replay && source <(head -n 6 reset.sh) && export CUDA_VISIBLE_DEVICES=0 GIBSON_DEVICE_ID=0 && cat > {stage}/hand.py && seq 0 11 | xargs -P 6 -n1 bash -c 'timeout 180 python -u {stage}/hand.py "$0" > {stage}/hand"$0".log 2>&1; grep -o "SAMPLE .*" {stage}/hand"$0".log'"""
rows=subprocess.check_output(["ssh","-o","BatchMode=yes","gpu2","bash -c "+shlex.quote(cmd)],input=src.encode())
samples=[json.loads(line[7:]) for line in rows.splitlines() if line.startswith(b"SAMPLE ")]
assert {r["key"] for r in samples}==set(ids)
(root/"hands.json").write_text(json.dumps(samples,indent=2))
