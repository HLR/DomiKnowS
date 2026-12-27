"""Run in the upstream EvalEnv environment. One fresh simulator per demo."""
from pathlib import Path
import json,sys
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as states
from igibson.object_states.open import get_relevant_joints
from igibson.object_states.utils import clear_cached_states
import pybullet as p
root=Path(__file__).parent
idx=int(sys.argv[1])
job=json.loads((root/"jobs.json").read_text())[idx]
env=EvalEnv(demo_name=job['key'],mode='headless',device_idx=0)
out=root/(str(idx)+'.jsonl')
def emit(**reading):
    with out.open("a") as f:print(json.dumps(dict(key=job["key"],**reading)),file=f)
try:
    objects=env.obj_name_to_obj
    emit(scene=env.scene.scene_id if hasattr(env.scene,"scene_id") else job["key"],instances=sorted(objects))
    destinations={t for a,t in job["actions"] if a.endswith("_inside")}
    def inside(target,step):
        receiver=objects.get(target)
        if receiver is None:return
        clear_cached_states(receiver)
        for name,obj in objects.items():
            if obj is receiver or states.Inside not in getattr(obj,'states',{}):continue
            try:
                clear_cached_states(obj)
                if obj.states[states.Inside].get_value(receiver):
                    emit(step=step,inside=[name,target],bodies=[obj.get_body_ids(),receiver.get_body_ids()])
            except Exception as e:emit(error=repr(e),step=step)
    for t in sorted(destinations):inside(t,-1)
    for t,obj in objects.items():
        try:
            if states.Open not in getattr(obj,"states",{}):continue
            joints=get_relevant_joints(obj)[1] or []
            if not joints:continue
            body=obj.get_body_ids()[0]
            emit(articulation=t,opened=bool(obj.states[states.Open].get_value()),joints=[
                [j.jointIndex,j.jointType,j.jointLowerLimit,j.jointUpperLimit,p.getJointState(body,j.jointIndex)[0]] for j in joints])
        except Exception as e:emit(error=repr(e),target=t)
    if destinations:
        for i,(a,t) in enumerate(job["actions"]):
            if t not in objects and t.startswith('t_shirt_'):t=t.replace('t_shirt_','t-shirt_')
            if a=="left_place_nextto_ontop" and t=="shelf_31_room_floor_closet_0":t="shelf_31,room_floor_closet_0"
            try:
                ok=bool(env.apply_action(a.upper().replace("REALEASE","RELEASE"),t))
                emit(step=i,action=a,target=t,executed=ok)
                if a.endswith("_inside"):inside(t,i)
            except Exception as e:emit(step=i,error=repr(e))
    emit(done=True)
finally:env.simulator.disconnect()
