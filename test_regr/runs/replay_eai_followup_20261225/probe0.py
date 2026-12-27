import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(8)
np.random.seed(8)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
env=EvalEnv(demo_name="rearranging_furniture_0_Pomaria_2_int_1_2021-06-22_16-39-21",mode='headless',device_idx=0)
try:
    objects=env.obj_name_to_obj
    for name,obj in objects.items():
        if not hasattr(obj,'get_body_ids'): continue
        b=obj.get_body_ids()[0]
        log(name=name,body=b,mass=p.getDynamicsInfo(b,-1)[0],box=p.getAABB(b),assist=bool(env.simulator.can_assisted_grasp(b,-1)))
    robot=env.robot
    log(robot=str(type(robot)),hands=str(getattr(robot,'parts',None)),mode=str(getattr(robot,'grasping_mode',None)),bodies=robot.get_body_ids())
    def observe():
        for name,obj in objects.items():
            if name not in ("chaise_longue_1","tea_bag_0","table_lamp_0","floor_lamp_1"):continue
            clear_cached_states(obj)
            for receiver,dest in objects.items():
                if name==receiver:continue
                for state in (st.NextTo,st.Inside):
                    try:
                        if obj.states[state].get_value(dest):log(obj=name,rel=state.__name__,dest=receiver)
                    except Exception:pass
    observe()
    for a,o in [("RIGHT_GRASP","table_lamp_0"),("RIGHT_PLACE_NEXTTO","door_29"),("RIGHT_GRASP","floor_lamp_1"),("RIGHT_PLACE_NEXTTO","window_27")]:
        log(op=a,obj=o,ok=bool(env.apply_action(a,o)))
    observe()
    log(goal=bool(env.task.check_success()[0]))
finally:env.simulator.disconnect()
