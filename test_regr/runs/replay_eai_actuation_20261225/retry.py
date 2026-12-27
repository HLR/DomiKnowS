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
    poses=[{"position":[-0.827548544131976,-1.2110462408018914,1.1095269494523294],"rotation":[0.5585057684301313,0.019465951538540915,0.6627671947869461,0.4984295626015875]},{"position":[-0.28856107190067476,-1.362943960970608,0.5568428068878624],"rotation":[0.8123128760298375,0.039982413869416956,-0.5546152785259173,-0.17592922111726578]},{"position":[-0.636323444987811,-1.7838171214408132,0.5526027818533421],"rotation":[0.2937314955842021,0.676774669858341,-0.48328845792974995,0.4713068227512582]},{"position":[-0.7097075194106405,-1.95353677647789,0.5950205391199425],"rotation":[0.7188877755926051,-0.36558522443489144,-0.5234210862358716,-0.27491485274911365]},{"position":[-0.8276126891018336,-1.9665613631696761,0.7478733324724038],"rotation":[0.24107115321135508,-0.6554310075248495,-0.3446273475922824,-0.6273172122266504]},{"position":[-0.33940944655568867,-1.979059716253937,0.6656244376490426],"rotation":[-0.22865352741371356,-0.43152305821134446,-0.8257393719833138,0.28224086201292214]},{"position":[-0.2741435774458552,-1.9351686535003034,0.6668859599826884],"rotation":[0.3511374914525447,0.4656665250301488,-0.20016503601691674,-0.787268129622371]},{"position":[-0.7363587263691576,-2.0729336825851195,0.776824727390066],"rotation":[0.4351088212952557,0.3187546207274711,0.8397227147406998,-0.0627819061868049]}]
    for i in range(40):
        count+=1
        p.restoreState(base)
        pose=poses[i%8]
        start=np.array(pose["position"])
        rot=pose["rotation"]
        if i>=8:start+=rng.normal(0,.004,3)
        airborne=0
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
            z=min(.165,max(0,(t-300)*.001))
            p.changeConstraint(cid,start+[0,0,z],rot)
            p.stepSimulation()
            if any(c[2] not in (body,h) and c[8]<-.001 for c in p.getContactPoints(bodyA=h)):
                other=True;break
            touching={c[3] for c in p.getContactPoints(h,body) if c[9]>0}
            contacted.update(touching)
            if t==300 and not touching:break
            lift=p.getBasePositionAndOrientation(body)[0][2]-orig[2]
            max_lift=max(max_lift,lift)
            if not any(c[2]!=h for c in p.getContactPoints(bodyA=body)):airborne+=1
            if t>=480 and len(touching)>=2 and lift>.04 and not any(c[2]!=h for c in p.getContactPoints(bodyA=body)):support+=1
        best=max(best,support)
        log(position=start.tolist(),rotation=rot,tick=t,initial_gap=min(c[8] for c in dist),touch=sorted(contacted),external=other,peak=max_lift,held_ticks=support,airborne=airborne)
        if support==120 or trials>=42:break
    log(count=count,free=free,trials=trials,best_ticks=best)
finally:env.simulator.disconnect()
