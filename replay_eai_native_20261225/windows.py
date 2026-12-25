import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states
from igibson.object_states.open import get_relevant_joints
random.seed(8)
np.random.seed(8)
key="locking_every_window_0_Merom_1_int_0_2021-11-01_14-51-10"
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
try:
    log(params=p.getPhysicsEngineParameters(),count=p.getNumBodies())
    for name in ['window_82','window_81','window_79','window_76']:
        obj=env.obj_name_to_obj[name]
        body=obj.get_body_ids()[0]
        joints=[j.jointIndex for j in get_relevant_joints(obj)[1]]
        state=obj.states[object_states.Open]
        log(name=name,body=body,joints=joints,open=bool(state.get_value()))
        for j in range(p.getNumJoints(body)):
            info=p.getJointInfo(body,j)
            log(j=j,kind=info[2],lo=info[8],hi=info[9],parent=info[16],q=p.getJointState(body,j)[0],dim=p.getAABB(body,j),mount=min((pt[8] for pt in p.getClosestPoints(body,body,.1,linkIndexA=j,linkIndexB=info[16])),default=None))
    log(multibody=[(i,p.getNumJoints(i)) for i in range(p.getNumBodies()) if p.getNumJoints(i)>0])
finally:
    env.simulator.disconnect()
