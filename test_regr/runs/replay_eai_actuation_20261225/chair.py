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
    rng=np.random.default_rng(817)
    points=[]
    for _ in range(1200):
        origin=rng.uniform(lo,hi)
        axis=int(rng.integers(2));sign=rng.choice([-1,1]);origin[axis]=hi[axis]+.01 if sign==1 else lo[axis]-.01
        hit=p.rayTest(origin,origin-np.eye(3)[axis]*sign*(hi[axis]-lo[axis]+.05))[0]
        if hit[0]==body:points.append(hit[3])
    log(surface_hits=len(points))
    for _ in range(6400):
        count+=1
        p.restoreState(base)
        yaw,tilt,roll=rng.uniform(-math.pi,math.pi,3)
        rot=p.getQuaternionFromEuler([math.pi+tilt,roll,yaw])
        target=(lo+hi)/2 if tea or not points else np.array(points[rng.integers(len(points))])
        dx=rng.uniform(-.03,.01)
        dy=rng.uniform(.048,.075)*(1 if tea else -1)
        dz=rng.uniform(.034,.06)
        start=target-np.array(p.rotateVector(rot,[dx,dy,dz]))
        p.resetBasePositionAndOrientation(h,start,rot)
        p.performCollisionDetection()
        if any(c[2]!=h and c[8]<0 for c in p.getContactPoints(bodyA=h)):continue
        free+=1
        dist=p.getClosestPoints(h,body,.015)
        if not dist or min(c[8] for c in dist)<0:continue
        trials+=1
        for j in range(1,11):
            info=p.getJointInfo(h,j)
            p.setJointMotorControl2(h,j,p.POSITION_CONTROL,targetPosition=info[8],force=info[10],maxVelocity=info[11])
        contacted=set(); support=0;other=False; max_lift=0
        for t in range(600):
            z=min(.06,max(0,(t-420)*.0005))
            p.changeConstraint(cid,start+[0,0,z],rot)
            p.stepSimulation()
            if any(c[2] not in (body,h) and c[8]<-.001 for c in p.getContactPoints(bodyA=h)):
                other=True;break
            touching={c[3] for c in p.getContactPoints(h,body) if c[9]>0}
            contacted.update(touching)
            if t==420 and not touching:break
            lift=p.getBasePositionAndOrientation(body)[0][2]-orig[2]
            max_lift=max(max_lift,lift)
            if t>=540 and len(touching)>=2 and lift>.04 and not any(c[2]!=h for c in p.getContactPoints(bodyA=body)):support+=1
        best=max(best,support)
        log(position=start.tolist(),rotation=rot,tick=t,initial_gap=min(c[8] for c in dist),touch=sorted(contacted),external=other,peak=max_lift,held_ticks=support)
        if support==60 or trials>=42:break
    log(count=count,free=free,trials=trials,best_ticks=best)
finally:env.simulator.disconnect()
