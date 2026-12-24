"""Diagnostic only. Replay passive motion from zero velocity in isolated component scenes."""
import os, json
from pathlib import Path
import numpy as np
from dm_control import mjcf
a = Path(os.environ["VLABENCH_ROOT"])/"assets"
cases = json.loads(Path(__file__).with_name("toys.json").read_text())
def settle(cs):
 root=mjcf.RootElement()
 root.option.timestep=.001
 for index,c in enumerate(cs):
  body=mjcf.from_path(str(a/c['xml_path']))
  body.model=f'body{index}'
  frame=root.attach(body)
  frame.pos=c['position']
  frame.quat=c['orientation']
  if index!=0:
   frame.add('freejoint')
  if index==1:
   receiver=frame
 physics=mjcf.Physics.from_mjcf_model(root)
 physics.forward()
 def measure():
  return np.array(physics.bind(receiver).xpos).copy(),float(np.degrees(np.arccos(np.clip(physics.bind(receiver).xmat[-1],-1,1))))
 before,theta=measure()
 physics.step(1000)
 after,phi=measure()
 return dict(before_deg=theta,after_deg=phi,travel_m=float(np.linalg.norm(after-before)),height_m=float(after[2]))
for key,cs in cases.items():
 try: print(json.dumps(dict(episode=key,**settle(cs))))
 except Exception as e: print(key,type(e).__name__,str(e)[:160])
