"""Read the native reset only, before executing any reference action."""
import subprocess,shlex,json
from pathlib import Path
ids=list(json.loads(Path(__file__).with_name("cases.json").read_text()))
for key,target,floor in [(ids[0],"coffee_table_4","room_floor_living_room_0"),
                         (ids[10],"breakfast_table_44","room_floor_kitchen_0")]:
    code=f"""
import os,json
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states
env=EvalEnv(demo_name={key!r},mode='headless',device_idx=0)
try:
    objects=env.simulator.scene.objects_by_name
    t=objects[{target!r}]
    floor=env.obj_name_to_obj[{floor!r}]
    print("READING",json.dumps(dict(key={key!r},target=t.name,category=t.category,
          floor=floor.name,onfloor=bool(t.states[object_states.OnFloor].get_value(floor)),
          scoped=t.name in env.obj_name_to_obj,position=t.get_position().tolist())),flush=True)
finally:
    env.simulator.disconnect()
"""
    cmd='cd ~/experiments/eai_igibson_replay && source <(head -n 6 reset.sh) && python -u -'
    subprocess.run(["ssh","-o","BatchMode=yes","gpu2","bash -c "+shlex.quote(cmd)],input=code.encode(),check=True)
