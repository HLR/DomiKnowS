import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(8)
np.random.seed(8)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
key="filling_a_Christmas_stocking_0_Rs_int_0_2021-06-04_18-47-42"
from igibson.object_states.open import get_relevant_joints
env=EvalEnv(demo_name=key,mode="headless",device_idx=0)
try:
    for name,obj in env.obj_name_to_obj.items():
        if not name.startswith("stocking_"):continue
        b=obj.get_body_ids()[0]
        lo,hi=np.array(p.getAABB(b))
        pos,q=p.getBasePositionAndOrientation(b)
        mat=np.array(p.getMatrixFromQuaternion(q)).reshape(3,3)
        log(name=name,axes=mat.tolist(),pos=pos)
        center=(lo+hi)/2
        extent=np.linalg.norm(hi-lo)
        found=False
        for axis in (mat[:,0],-mat[:,0],mat[:,1],-mat[:,1],mat[:,2],-mat[:,2]):
            vector=np.eye(3)[np.argmin(abs(axis))]
            x=np.cross(axis,vector);x=x/np.linalg.norm(x)
            y=np.cross(axis,x)
            # Sample interior locations in a plane normal to a possible mouth.
            offsets=[np.zeros(3)]+[.006*(np.cos(a)*x+np.sin(a)*y) for a in np.arange(8)*np.pi/4]
            directions=np.array([np.cos(a)*x+np.sin(a)*y for a in np.arange(32)*np.pi/16])
            for i in np.arange(-.21,.215,.014):
                for j in np.arange(-.21,.215,.014):
                    start=center+axis*extent+x*i+y*j
                    hits=p.rayTestBatch((start+offsets).tolist(),(start+offsets-axis*extent*2).tolist())
                    if any(h[0]!=b or np.dot(axis,h[4])<.45 for h in hits):continue
                    point=start-axis*(min(h[2] for h in hits)*2*extent-.012)
                    if any(point<lo) or any(point>hi):continue
                    side=p.rayTestBatch([point.tolist()]*32,(point+directions*extent).tolist())
                    if any(h[0]!=b or h[2]*extent<.008 for h in side):continue
                    log(key=key,sensor="rigid_mouth",receiver=name,bodies=obj.get_body_ids(),joints=[p.getJointInfo(b,i)[2] for i in range(p.getNumJoints(b))],opening_joints=len(get_relevant_joints(obj)[1] or []),constraints=[i for i in range(p.getNumConstraints()) if b in p.getConstraintInfo(p.getConstraintUniqueId(i))[0:3:2]],box=[lo.tolist(),hi.tolist()],witness=dict(point=point.tolist(),axis=axis.tolist(),basis=[x.tolist(),y.tolist()],side=[[h[0],h[2]*extent] for h in side],down=[[h[0],h[3],float(np.dot(axis,h[4]))] for h in hits]))
                    found=True;break
                if found:break
            if found:break
        log(receiver=name,found=found)
finally:env.simulator.disconnect()
