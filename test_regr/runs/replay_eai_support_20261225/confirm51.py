import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(51)
np.random.seed(51)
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
    base=p.saveState()
    orig=np.array(p.getBasePositionAndOrientation(body)[0])
    rng=np.random.default_rng(42)
    trials=0
    log(joints=[p.getJointInfo(h,j)[8:12] for j in range(1,11)])
    for i in range(1):
        p.restoreState(base)
        yaw=3*math.pi/2
        tilt=-.19809266286831184 if i==0 else rng.uniform(-.23,-.14)
        inv=0
        rot=p.multiplyTransforms([0]*3,p.getQuaternionFromEuler([tilt,0,0]),[0]*3,p.getQuaternionFromEuler([0,math.pi*inv,yaw]))[1]
        motors=[]
        for j in range(1,11):
            info=p.getJointInfo(h,j)
            q=0.
            p.resetJointState(h,j,q)
            motors.append([j,q,info[10],info[11]])
            p.setJointMotorControl2(h,j,p.POSITION_CONTROL,targetPosition=q,force=info[10],maxVelocity=info[11])
        start=np.array([-.4691902716253574,-1.514511845947788,.55])
        if i:start[:2]+=rng.uniform([-.007,-.009],[.008,.009])
        start[2]=.57
        p.resetBasePositionAndOrientation(h,start,rot)
        gap=min(c[8] for c in p.getClosestPoints(h,body,.18))
        start[2]+=gap-.008
        p.resetBasePositionAndOrientation(h,start,rot)
        p.performCollisionDetection()
        gap=min(c[8] for c in p.getClosestPoints(h,body,.18))
        if gap<=0 or any(c[2]!=h and c[8]<0 for c in p.getContactPoints(bodyA=h)):continue
        trials+=1
        data=[]
        for t in range(600):
            z=min(.145,max(0,(t-165)*.0005))
            p.changeConstraint(cid,start+[0,0,z],rot)
            p.stepSimulation()
            contacts=sorted(set(c[3] for c in p.getContactPoints(h,body) if c[9]>0))
            other=[c[2] for c in p.getContactPoints(bodyA=body) if c[2]!=h]
            outside=[c[8] for c in p.getContactPoints(bodyA=h) if c[2] not in (body,h)]
            attached=any(body in p.getConstraintInfo(p.getConstraintUniqueId(i))[0:3:2] for i in range(p.getNumConstraints()))
            delta=np.array(p.getBasePositionAndOrientation(body)[0])-orig
            data.append([t,delta.tolist(),contacts,other,outside,attached])
            if outside or t>=480 and (other or delta[2]<.04 or len(set(contacts)-{0})<2):break
        log(last=np.linalg.norm(delta-data[480][1]) if t>=480 else None,i=i,trials=trials,tilt=tilt,start=start.tolist(),tick=t,delta=delta.tolist(),contact=contacts,other=other,outside=outside,free=sum(not r[3] for r in data))
        if t==599 and np.linalg.norm(delta[:2])<.031 and np.linalg.norm(delta-data[480][1])<.01 and all(not r[3] and r[1][2]>=.04 and len(set(r[2])-{0})>=2 for r in data[480:]):
            log(key=key,action="right_grasp",subject=obj.name,prefix=[["right_grasp","table_lamp_0"],["right_place_nextto","door_29"],["right_grasp","floor_lamp_1"],["right_place_nextto","window_27"]],sensor="physical_hand",wrist=start.tolist(),rotation=rot,motors=motors,initial_gap=gap,dt=p.getPhysicsEngineParameters()["fixedTimeStep"],ticks=data)
            for k in range(240):
                p.stepSimulation()
                if any(c[2]!=h for c in p.getContactPoints(bodyA=body)):break
            log(extra=k,delta=(np.array(p.getBasePositionAndOrientation(body)[0])-orig).tolist())
            break
        if trials>=32:break
finally:env.simulator.disconnect()
