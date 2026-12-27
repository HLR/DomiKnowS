import json,sys,random
from pathlib import Path
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.open import get_relevant_joints
import pybullet as p
import follow_controller as ctrl
root=Path(__file__).parent
idx=int(sys.argv[1])
job=json.loads((root/"jobs.json").read_text())[idx]
random.seed(8)
np.random.seed(8)
class Replay(EvalEnv):
    def get_relevant_objects(self):
        super().get_relevant_objects()
        if job["key"].startswith("making_tea_"):
            table=self.simulator.scene.objects_by_name["breakfast_table_44"]
            if table.name not in self.obj_name_to_obj:
                self.obj_name_to_idx[table.name]=len(self.addressable_objects)
                self.addressable_objects.append(table)
                self.obj_name_to_obj[table.name]=table
env=Replay(demo_name=job['key'],mode='headless',device_idx=0)
def emit(**data):
    with (root/(str(idx)+'.jsonl')).open("a") as f:print(json.dumps(dict(key=job["key"],**data)),file=f)
def paired(obj,opening):
    b=obj.get_body_ids()[0]
    state=obj.states[st.Open]
    state.clear_cached_value()
    initial=bool(state.get_value())
    pose=np.array(p.getBasePositionAndOrientation(b)[0])
    readings=[]
    with ctrl.sandbox(p):
        for tick in range(241):
            if tick:p.stepSimulation()
            if tick not in [0,60,240]:continue
            state.clear_cached_value()
            current=bool(state.get_value())
            change=float(np.linalg.norm(np.array(p.getBasePositionAndOrientation(b)[0])-pose))
            result=motor(obj,opening)
            readings.append(dict(tick=tick,changed=current!=initial,displacement=change,result=result))
    state.clear_cached_value()
    return readings

def motor(obj,opening):
    b=obj.get_body_ids()[0]
    js=[j.jointIndex for j in get_relevant_joints(obj)[1]]
    state=obj.states[st.Open]
    q={j:p.getJointState(b,j)[0] for j in js}
    with ctrl.sandbox(p):
        if not state.set_value(opening,fully=True):return dict(status="no_goal")
        goals={j:p.getJointState(b,j)[0] for j in js if abs(p.getJointState(b,j)[0]-q[j])>1e-6}
    state.clear_cached_value()
    candidates=[]
    for j in goals:
        with ctrl.sandbox(p):
            p.resetJointState(b,j,goals[j])
            state.clear_cached_value()
            eligible=bool(state.get_value())==opening
        state.clear_cached_value()
        sample=ctrl.drive_fixture(p,b,{j:goals[j]},observe=lambda *args:None)
        sample.pop("samples_m",None)
        sample.update(joint=j,goal=goals[j],satisfies_open_state=eligible)
        candidates.append(sample)
    return dict(body=b,start=q,candidates=candidates)
try:
    objs=env.obj_name_to_obj
    valid=True
    for i,(a,t) in enumerate(job["actions"]):
        if t not in objs and t.startswith('t_shirt_'):t=t.replace('t_shirt_','t-shirt_')
        if a=="left_place_nextto_ontop" and t=="shelf_31_room_floor_closet_0":t="shelf_31,room_floor_closet_0"
        data=dict(index=i,action=a,target=t,prefix_ok=valid)
        if a in ('open','close'):
            try:data["motor"]=paired(objs[t],a=="open")
            except Exception as exc:data["motor"]=dict(status="error",error=repr(exc))
        held=env.action_env.robot_inventory.get(a.split('_')[0]+'_hand')
        try:ok=bool(env.apply_action(a.upper().replace("REALEASE","RELEASE"),t))
        except Exception as exc:ok=False;data["error"]=repr(exc)
        data["executed"]=ok
        valid &= ok
        emit(**data)
    emit(done=True)
finally:env.simulator.disconnect()
