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
tea=False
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
    cid=next(p.getConstraintUniqueId(i) for i in range(p.getNumConstraints()) if p.getConstraintInfo(p.getConstraintUniqueId(i))[0]==h)
    assert p.getConstraintInfo(cid)[2]==-1
    base=p.saveState()
    orig=np.array(p.getBasePositionAndOrientation(body)[0])
    lo,hi=map(np.array,p.getAABB(body))
    count=0;free=0;trials=0;best=0
    import itertools
    for yaw,tilt,dy,dz,dx in itertools.product(range(8),[0,-0.5,0.5,-1.2,1.2],[.055,.065],[.05,.036,.065],[-.018,0]):
        count+=1
        p.restoreState(base)
        rot=p.getQuaternionFromEuler([math.pi+tilt,0,yaw*math.pi/4])
        target=(lo+hi)/2
        if not tea:target[2]=hi[2]-.015
        start=target-np.array(p.rotateVector(rot,[dx,dy,dz]))
        p.resetBasePositionAndOrientation(h,start,rot)
        p.performCollisionDetection()
        if any(c[2]!=h and c[8]<0 for c in p.getContactPoints(bodyA=h)):continue
        free+=1
        if not p.getClosestPoints(h,body,.035):continue
        trials+=1
        for j in range(1,11):
            info=p.getJointInfo(h,j)
            p.setJointMotorControl2(h,j,p.POSITION_CONTROL,targetPosition=info[8],force=info[10],maxVelocity=info[11])
        contacted=set(); support=0;other=False; max_lift=0
        for t in range(480):
            z=min(.06,max(0,(t-300)*.0005))
            p.changeConstraint(cid,start+[0,0,z],rot)
            p.stepSimulation()
            if any(c[2] not in (body,h) and c[8]<-.001 for c in p.getContactPoints(bodyA=h)):
                other=True;break
            touching={c[3] for c in p.getContactPoints(h,body) if c[9]>0}
            contacted.update(touching)
            if t==300 and not touching:break
            lift=p.getBasePositionAndOrientation(body)[0][2]-orig[2]
            max_lift=max(max_lift,lift)
            if t>=420 and len(touching)>=2 and lift>.04 and not any(c[2]!=h for c in p.getContactPoints(bodyA=body)):support+=1
        best=max(best,support)
        if support or max_lift>.015:log(pose=[yaw,tilt,dy,dz,dx],touch=sorted(contacted),external=other,peak=max_lift,held_ticks=support)
        if support==60 or trials>=30:break
    log(count=count,free=free,trials=trials,best_ticks=best)
finally:env.simulator.disconnect()
