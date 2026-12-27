import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(8)
np.random.seed(8)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
env=EvalEnv(demo_name="making_tea_0_Wainscott_0_int_0_2021-10-26_12-49-48",mode='headless',device_idx=0)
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
    for a,o in [("OPEN","bottom_cabinet_no_top_80"),("RIGHT_GRASP","teapot_0")]:
        log(op=a,obj=o,ok=bool(env.apply_action(a,o)))
    observe()
    log(goal=bool(env.task.check_success()[0]))
finally:env.simulator.disconnect()
