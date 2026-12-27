from pathlib import Path
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
import json,sys,pybullet as p,random
root=Path(__file__).parent
idx=int(sys.argv[1])
job=json.loads((root/'cuts.json').read_text())[idx]
key=job['key']
random.seed(8)
np.random.seed(8)
class Replay(EvalEnv):
    def get_relevant_objects(self):
        super().get_relevant_objects()
        if key.startswith("making_tea_"):
            table=self.simulator.scene.objects_by_name["breakfast_table_44"]
            if table.name not in self.obj_name_to_obj:
                self.obj_name_to_idx[table.name]=len(self.addressable_objects)
                self.addressable_objects.append(table)
                self.obj_name_to_obj[table.name]=table
env=Replay(demo_name=key,mode="headless",device_idx=0)
def emit(**data):
    with (root/("cut"+str(idx)+".jsonl")).open('a') as f:print(json.dumps(dict(key=key,**data)),file=f)
try:
    objs=env.obj_name_to_obj
    for name,obj in objs.items():
        if st.Slicer in getattr(obj,"states",{}):
            emit(sensor="slicer",name=name,bodies=obj.get_body_ids(),capability=type(obj.states[st.Slicer]).__name__)
    prefix=[]
    valid=True
    for a,t in job["actions"]:
        if a=="slice":
            obj=objs[t]
            b=obj.get_body_ids()[0]
            clear_cached_states(obj)
            relations=[]
            for n,other in objs.items():
                if n==t:continue
                for state in (st.Inside,st.OnTop,st.OnFloor):
                    try:
                        if obj.states[state].get_value(other):relations.append([state.__name__,n])
                    except Exception:pass
            saved=p.saveState()
            frames=[]
            try:
                for i in range(61):
                    if i:p.stepSimulation()
                    frames.append([p.getBasePositionAndOrientation(b)[0],[[c[2],c[7][2],c[9]] for c in p.getContactPoints(bodyA=b) if c[9]>0]])
            finally:p.restoreState(saved);p.removeState(saved)
            emit(sensor="slice_setup",target=t,prefix=prefix,valid=valid,body=b,relations=relations,
                hands={k:getattr(v,"name",None) for k,v in env.action_env.robot_inventory.items()},
                actors=env.robot.get_body_ids(),dt=p.getPhysicsEngineParameters()["fixedTimeStep"],frames=frames)
        try:ok=bool(env.apply_action(a.upper().replace("REALEASE","RELEASE"),t))
        except Exception as exc:ok=False;emit(error=repr(exc))
        if not ok:emit(failed=[a,t])
        valid &= ok
        prefix.append([a,[t]])
        if not any(u=="slice" for u,v in job["actions"][len(prefix):]):break
    emit(done=True)
finally:env.simulator.disconnect()
