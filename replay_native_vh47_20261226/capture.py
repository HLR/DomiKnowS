import json,sys,random
from pathlib import Path
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.open import get_relevant_joints
import pybullet as p
import follow_controller as ctrl
root=Path(__file__).parent
idx=int(sys.argv[1])
job=json.loads((root/"jobs.json").read_text())[idx]
random.seed(47)
np.random.seed(47)
class Replay(EvalEnv):
    def get_relevant_objects(self):
        super().get_relevant_objects()
        if job["key"].startswith("making_tea_"):
            table=self.simulator.scene.objects_by_name["breakfast_table_44"]
            if table.name not in self.obj_name_to_obj:
                self.obj_name_to_idx[table.name]=len(self.addressable_objects)
                self.addressable_objects.append(table)
                self.obj_name_to_obj[table.name]=table
env=Replay(demo_name=job['key'],mode='headless',device_idx=0)
def emit(**data):
    with (root/(str(idx)+'.jsonl')).open("a") as f:print(json.dumps(dict(key=job["key"],**data)),file=f)
def motor(obj,opening):
    b=obj.get_body_ids()[0]
    js=[j.jointIndex for j in get_relevant_joints(obj)[1]]
    state=obj.states[st.Open]
    q={j:p.getJointState(b,j)[0] for j in js}
    with ctrl.sandbox(p):
        if not state.set_value(opening,fully=True):return dict(status="no_goal")
        goals={j:p.getJointState(b,j)[0] for j in js if abs(p.getJointState(b,j)[0]-q[j])>1e-6}
    state.clear_cached_value()
    # Include the parent and all moving descendants.
    trace=[]
    def record(tick,dt,gap):
        trace.append([gap]+[p.getJointState(b,j)[0] for j in goals])
    res=ctrl.drive_fixture(p,b,goals,observe=record)
    res.pop("samples_m",None)
    pair=res.get("obstacle")
    if pair:
        i,other,part=pair
        res["same_body"]=b==other
        res["parent_hit"]=b==other and p.getJointInfo(b,i)[16]==part
        res["shapes"]=[len(p.getCollisionShapeData(body,link)) for body,link in ((b,i),(other,part))]
        res["links"]=[(p.getJointInfo(body,link)[12] if link>=0 else p.getBodyInfo(body)[0]).decode(errors="replace") for body,link in ((b,i),(other,part))]
    return dict(res,goals=goals,trace=trace)
try:
    objs=env.obj_name_to_obj
    valid=True
    for i,(a,t) in enumerate(job["actions"]):
        if t not in objs and t.startswith('t_shirt_'):t=t.replace('t_shirt_','t-shirt_')
        if a=="left_place_nextto_ontop" and t=="shelf_31_room_floor_closet_0":t="shelf_31,room_floor_closet_0"
        data=dict(index=i,action=a,target=t,prefix_ok=valid)
        if a in ('open','close'):
            try:data["motor"]=motor(objs[t],a=="open")
            except Exception as exc:data["motor"]=dict(status="error",error=repr(exc))
        if t in objs:
            obj=objs[t]
            data['model']=str(getattr(obj,'model_path',None))
            data['metadata_keys']=sorted((getattr(obj,'metadata',None) or {}).keys()) if isinstance(getattr(obj,'metadata',None),dict) else []
            data['states']=sorted(k.__name__ for k in obj.states)
            import xml.etree.ElementTree as ET
            urdf=getattr(obj,"filename",None)
            if urdf and Path(urdf).is_file():
                tree=ET.parse(urdf)
                data["urdf"]=str(urdf)
                data["tags"]=sorted({n.tag for n in tree.iter()})
                data["contact_materials"]=[m.attrib for m in tree.findall(".//collision//material")]
                data["materials"]=sorted({m.get("name","") for m in tree.findall(".//material")})
        held=env.action_env.robot_inventory.get(a.split('_')[0]+'_hand')
        try:ok=bool(env.apply_action(a.upper().replace("REALEASE","RELEASE"),t))
        except Exception as exc:ok=False;data["error"]=repr(exc)
        data["executed"]=ok
        valid &= ok
        if '_place_' in a:
            data["held"]=getattr(held,"name",None)
            try:
                data["settle"]=ctrl.settle_placement(p,held,objs.get(t),contacts_only=True) if ok else dict(status="action_failed")
            except Exception as exc:data["settle"]=dict(status="error",error=repr(exc))
        emit(**data)
    emit(done=True,goal=bool(env.task.check_success()[0]))
finally:env.simulator.disconnect()





