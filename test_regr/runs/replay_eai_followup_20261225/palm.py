import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(8)
np.random.seed(8)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
import math,sys
tea=True
key=["rearranging_furniture_0_Pomaria_2_int_1_2021-06-22_16-39-21","making_tea_0_Wainscott_0_int_0_2021-10-26_12-49-48"][int(tea)]
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
robot=env.robot
hand="left_hand" if tea else "right_hand"
obj=env.obj_name_to_obj["tea_bag_0" if tea else "chaise_longue_1"]
body=obj.get_body_ids()[0]
try:
    for a,o in ([("OPEN","bottom_cabinet_no_top_80"),("RIGHT_GRASP","teapot_0")] if tea else [("RIGHT_GRASP","table_lamp_0"),("RIGHT_PLACE_NEXTTO","door_29"),("RIGHT_GRASP","floor_lamp_1"),("RIGHT_PLACE_NEXTTO","window_27")]):
        assert env.apply_action(a,o)
    h=robot.links[hand+"_palm"].body_id
    log(target=p.getBasePositionAndOrientation(body),box=p.getAABB(body),hand=h,base=p.getBasePositionAndOrientation(h),mass=p.getDynamicsInfo(body,-1)[:2])
    pos,rot=p.getBasePositionAndOrientation(h)
    inv=p.invertTransform(pos,rot)
    def links():
        for j in range(p.getNumJoints(h)):
            xy=p.getLinkState(h,j)
            log(j=j,xyz=np.round(p.multiplyTransforms(*inv,*xy[:2])[0],3).tolist())
    links()
    for j in range(1,11):p.resetJointState(h,j,p.getJointInfo(h,j)[8])
    links()
    log(info=[p.getConstraintInfo(p.getConstraintUniqueId(i)) for i in range(p.getNumConstraints()) if h in p.getConstraintInfo(p.getConstraintUniqueId(i))[:3]])
finally:env.simulator.disconnect()
