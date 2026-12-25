"""Separate disposable native containment probes. Do not equate a capacity witness with a safe plan."""
from pathlib import Path
import sys,json,random
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
import pybullet as p
root=Path(__file__).parent
idx=int(sys.argv[1])
key=json.loads((root/'receivers.json').read_text())[idx]
random.seed(123)
np.random.seed(123)
env=EvalEnv(demo_name=key,mode='headless',device_idx=0)
def emit(**data):
    with (root/("receiver"+str(idx)+".jsonl")).open('a') as f:print(json.dumps(dict(key=key,**data)),file=f)
try:
    objs=env.obj_name_to_obj
    emit(instances=sorted(objs))
    for name,obj in objs.items():
        if "_part_" in name:
            owner=env.simulator.scene.objects_by_id[obj.get_body_ids()[0]]
            for member in getattr(owner,"_multiplexed_objects",[]):
                if obj in getattr(member,"objects",[]):
                    parents=[k for k,v in objs.items() if v in owner._multiplexed_objects]
                    emit(part=name,parents=parents,bodies=obj.get_body_ids())
    for name,dest in objs.items():
        if not name.startswith("sink_"):continue
        receiver=dest.get_body_ids()[0]
        lo,hi=np.array(p.getAABB(receiver))
        pts=np.array([(x,y,hi[2]+.03) for x in np.linspace(lo[0],hi[0],21)[2:-2] for y in np.linspace(lo[1],hi[1],21)[2:-2]])
        hits=p.rayTestBatch(pts.tolist(),(pts-[0,0,hi[2]-lo[2]+.04]).tolist())
        good=[v[3] for v in hits if v[0]==receiver and v[4][2]>.9]
        emit(sink=name,box=[lo.tolist(),hi.tolist()],vertical_hits=good)
        if not good:continue
        targets=[]
        for k,obj in objs.items():
            if k==name or st.Inside not in getattr(obj,'states',{}):continue
            if len(obj.get_body_ids())!=1:continue
            b=obj.get_body_ids()[0]
            m=p.getDynamicsInfo(b,-1)[0]
            if 0<m<15:targets.append((m,k))
        for _,k in sorted(targets)[:3]:
            obj=objs[k];b=obj.get_body_ids()[0]
            center=(lo+hi)/2
            saved=p.saveState()
            try:
                for j in range(90):
                    point=sorted(good,key=lambda q:q[2]+.1*np.linalg.norm(np.array(q[:2])-center[:2]))[j%20]
                    p.restoreState(saved)
                    rot=p.getQuaternionFromEuler([np.pi/2*(j%3),np.pi/2*((j//3)%3),np.pi/4*((j//9)%8)])
                    p.resetBasePositionAndOrientation(b,p.getBasePositionAndOrientation(b)[0],rot)
                    aabb=np.array(p.getAABB(b))
                    delta=np.array(point)-(aabb[0]+aabb[1])/2
                    delta[2]=point[2]+.02+.025*(j%4)-aabb[0,2]
                    pos,rot=p.getBasePositionAndOrientation(b)
                    p.resetBasePositionAndOrientation(b,pos+delta,rot)
                    if p.getClosestPoints(b,receiver,0):continue
                    for _ in range(120):p.stepSimulation()
                    clear_cached_states(obj);clear_cached_states(dest)
                    ok=bool(obj.states[st.Inside].get_value(dest))
                    emit(probe=k,receiver=name,point=point,rot=rot,confirmed=ok,bodies=[obj.get_body_ids(),dest.get_body_ids()])
                    if ok:break
            finally:
                p.restoreState(saved);p.removeState(saved)
    emit(done=True)
finally:env.simulator.disconnect()
