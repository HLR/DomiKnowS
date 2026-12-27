"""Run in the installed VLABench environment. No answer or reference labels needed.

Provide the asset inventory dispensers.json beside this script. Set VLABENCH_ROOT
and MUJOCO_GL for the native installation before running.
"""
import os, json, inspect
from pathlib import Path
import numpy as np
from dm_control import mjcf
from VLABench.tasks.components.specific_entities.common_containers import Mirrors
from VLABench.tasks.condition import PourCondition
a = Path(os.environ["VLABENCH_ROOT"])/"assets"
inputs = json.loads(Path(__file__).with_name("dispensers.json").read_text())
from VLABench.tasks.components.entity import CommonGraspedEntity
from VLABench.tasks.components.specific_entities.mul_texture_entities import ChemistryTube
def probe(c):
 cls = ChemistryTube if c['class']=='ChemistryTube' else CommonGraspedEntity
 obj=cls(**dict(c,xml_path=str(a/c['xml_path'])))
 model=mjcf.RootElement()
 frame=model.attach(obj.mjcf_model)
 frame.add("freejoint")
 physics=mjcf.Physics.from_mjcf_model(model)
 condition=PourCondition(obj)
 readings=[]
 for q in ([1,0,0,0],[0,1,0,0]):
  physics.data.qpos[3:7]=q
  physics.forward()
  readings.append(bool(condition.is_met(physics)))
 print(json.dumps(dict(path=c['xml_path'],upright=readings[0],inverted=readings[1],sensors=physics.model.nsensor,fields=sorted(obj.save(physics)))))
for c in inputs:
 try:probe(c)
 except Exception as e: print(c["xml_path"],type(e).__name__,str(e)[:190])

# Deliberate counterfactuals to test what can be inferred from image pixels.
# These values must never be treated as observations of a benchmark reset.
path=str(a/'obj/meshes/tools/mirror/mirror.xml')
try: Mirrors(name='mirrors',xml_path=path)
except Exception as ex: print(type(ex).__name__,str(ex)[:140])
print(inspect.getsource(PourCondition.is_met))
panel=Mirrors(name='mirrors',xml_path=path,reflectance=[.3,.6,.9],option_buttons=['b0','b1','b2'])
model=mjcf.RootElement()
model.attach(panel.mjcf_model)
model.worldbody.add('geom',type='sphere',size=[.07],pos=[0,-.35,.2],rgba=[1,0,0,1])
model.worldbody.add('camera',pos=[0,-1.2,.25],xyaxes=[1,0,0,0,0,1])
model.worldbody.add('light',pos=[0,-1,1],dir=[0,1,-1])
for x in [-.25,.25]:
 model.worldbody.add('geom',type='sphere',size=[.04],pos=[x,-.35,.2],rgba=[0,1,1,1])
physics=mjcf.Physics.from_mjcf_model(model)
physics.forward()
from dm_control.mujoco.wrapper import core
opt=core.MjvOption()
opt.geomgroup[3]=0
import itertools,hashlib
for ratios in itertools.permutations([.3,.6,.9]):
 physics.model.mat_reflectance[-3:]=ratios
 physics.forward()
 img=physics.render(300,480,camera_id=0,scene_option=opt)
 print(ratios,hashlib.sha256(img.tobytes()).hexdigest()[:20],img.std())
