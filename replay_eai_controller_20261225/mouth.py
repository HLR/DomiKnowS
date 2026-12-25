"""Identify open cavities in the actual native rigid collision model."""
from pathlib import Path
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson.object_states.open import get_relevant_joints
import json,sys,pybullet as p
root=Path(__file__).parent
idx=int(sys.argv[1])
key,names=json.loads((root/'receivers.json').read_text())[idx]
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
def emit(**data):
    with (root/("receiver"+str(idx)+".jsonl")).open('a') as f:print(json.dumps(dict(key=key,**data)),file=f)
try:
    for name in names:
        obj=env.obj_name_to_obj[name]
        bodies=obj.get_body_ids()
        b=bodies[0]
        joints=[p.getJointInfo(b,i)[2] for i in range(p.getNumJoints(b))]
        data=dict(receiver=name,bodies=bodies,joints=joints,opening_joints=len(get_relevant_joints(obj)[1] or []),constraints=[i for i in range(p.getNumConstraints()) if b in p.getConstraintInfo(p.getConstraintUniqueId(i))[0:3:2]])
        if len(bodies)!=1 or any(j!=p.JOINT_FIXED for j in joints) or data["opening_joints"] or data["constraints"]:
            emit(**data);continue
        lo,hi=np.array(p.getAABB(b))
        data["box"]=[lo.tolist(),hi.tolist()]
        center=(lo+hi)/2
        span=max(hi-lo)+.025
        # A continuous family of 9 parallel vertical rays must reach the
        # cavity floor from outside. Ray hits on any other object veto it.
        offsets=[[0,0,0]]+[[.006*np.cos(a),.006*np.sin(a),0] for a in np.arange(8)*np.pi/4]
        directions=np.array([[np.cos(a),np.sin(a),0] for a in np.arange(32)*np.pi/16])
        best=None
        for x in np.linspace(-.32,.32,13):
            for y in np.linspace(-.32,.32,13):
                top=center+(hi-lo)*[x,y,.5]+[0,0,.01]
                pts=top+offsets
                down=p.rayTestBatch(pts.tolist(),(pts-[0,0,span]).tolist())
                if any(h[0]!=b or h[4][2]<.45 for h in down):continue
                z=max(h[3][2] for h in down)+.012
                if z>hi[2]-.002:continue
                point=np.array([top[0],top[1],z])
                side=p.rayTestBatch([point.tolist()]*32,(point+directions*span).tolist())
                if any(h[0]!=b or h[2]*span<.008 for h in side):continue
                radius=min(h[2]*span for h in side)
                if best and radius<=best["radius"]:continue
                best=dict(radius=radius,point=point.tolist(),down=[[h[0],h[3],h[4][2]] for h in down],side=[[h[0],h[2]*span] for h in side])
        emit(**data,witness=best)
    emit(done=True)
finally:env.simulator.disconnect()
