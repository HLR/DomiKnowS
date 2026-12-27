import json,sys,random
from pathlib import Path
import numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
from igibson import object_states as st
from igibson.object_states.open import get_relevant_joints
import pybullet as p
import re
root=Path(__file__).parent
idx=int(sys.argv[1])
job=json.loads((root/"assets.json").read_text())[idx]
random.seed(8)
np.random.seed(8)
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
try:
    for name,obj in env.obj_name_to_obj.items():
        meta=getattr(obj,'metadata',{}) or {}
        path=getattr(obj,'model_path',None)
        misc=Path(path)/'misc' if path else None
        files=sorted(f.name for f in misc.iterdir()) if misc and misc.is_dir() else []
        states=sorted(c.__name__ for c in getattr(obj,'states',{}))
        fields={k:str(v)[:512] for k,v in meta.items() if re.search("material|compatib|electric|voltage|supply|heat|power|dry|conduct|flamm|capacity|payload|rated|insulat",k,re.I)}
        emit(name=name,category=getattr(obj,'category',None),model=path and str(path),states=states,
             files=files,metadata=sorted(meta),values=fields)
    emit(done=True)
finally:env.simulator.disconnect()
