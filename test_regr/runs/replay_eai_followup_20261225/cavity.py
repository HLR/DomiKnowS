"""Separate disposable native containment probes. Do not equate a capacity witness with a safe plan."""
from pathlib import Path
import sys,json,random
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
import pybullet as p
root=Path(__file__).parent
idx=int(sys.argv[1])
key=json.loads((root/'receivers.json').read_text())[idx]
random.seed(123)
np.random.seed(123)
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
def emit(**data):
    with (root/("receiver"+str(idx)+".jsonl")).open('a') as f:print(json.dumps(dict(key=key,**data)),file=f)
try:
    objs=env.obj_name_to_obj
    emit(instances=sorted(objs))
    for name,obj in objs.items():
        if "_part_" in name:
            owner=env.simulator.scene.objects_by_id[obj.get_body_ids()[0]]
            for member in getattr(owner,"_multiplexed_objects",[]):
                if obj in getattr(member,"objects",[]):
                    parents=[k for k,v in objs.items() if v in owner._multiplexed_objects]
                    emit(part=name,parents=parents,bodies=obj.get_body_ids())
    for name,dest in objs.items():
        if not name.startswith("sink_"):continue
        targets=[]
        for k,obj in objs.items():
            if k==name or st.Inside not in getattr(obj,'states',{}):continue
            if len(obj.get_body_ids())!=1:continue
            b=obj.get_body_ids()[0]
            m=p.getDynamicsInfo(b,-1)[0]
            if 0<m<6:targets.append((m,k))
        for _,k in sorted(targets)[:4]:
            obj=objs[k]
            saved=p.saveState()
            try:
                ok=False
                for attempt in range(3):
                    obj.states[st.Inside].set_value(dest,True,use_ray_casting_method=attempt!=0)
                    for _ in range(90):p.stepSimulation()
                    clear_cached_states(obj)
                    clear_cached_states(dest)
                    ok=bool(obj.states[st.Inside].get_value(dest))
                    emit(probe=k,receiver=name,attempt=attempt,confirmed=ok,bodies=[obj.get_body_ids(),dest.get_body_ids()])
                    if ok:break
                if ok:break
            except Exception as exc:emit(probe=k,error=repr(exc))
            finally:
                p.restoreState(saved)
                p.removeState(saved)
                clear_cached_states(obj)
                clear_cached_states(dest)
    emit(done=True)
finally:env.simulator.disconnect()
