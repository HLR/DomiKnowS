import os,random,json,sys,cv2,base64,traceback
import numpy as np
from test_regr.VLABenchAgentInterface.simulation.environment import create_environment
def repair(i,sc):
    cs=sc['components']
    def setpose(c,x,y,z):
        c.update(position=[x,y,z],orientation=[1.,0.,0.,0.])
    if 'toy' in i:
        if 'Spatial' in i:
            right=-1 if i.endswith('60') else 1
            near=1 if i.endswith('96') else -1
            setpose(cs[1],right*.28,near*.19,.77)
            setpose(cs[2],-right*.28,-near*.19,.78)
            for c,(x,y) in zip(cs[3:],[(-right*.26,near*.16),(right*.26,-near*.16),(0,.08)]):
                c['position']=[x,y,.84]
        else:
            setpose(cs[1],0,.15,.77)
            for c,(x,y) in zip(cs[2:],[(.27,.14),(-.27,.14),(.24,-.16),(-.24,-.16)]):
                c['position']=[x,y,.84]
    elif 'flower' in i:
        cs[3]['position']=[0,-.22,.91]
    else:
        setpose(cs[1],-.26,.16,.78)
        cs.append({'name':'tray_seen','class':'FlatContainer','xml_path':'obj/meshes/containers/tray/tray_0/model.xml'})
        setpose(cs[-1],.22,.08,.8)
        for c,(x,y) in zip(cs[2:],[(.21,.08),(.20,-.025),(.23,.19),(-.28,-.19),(-.13,-.19),(.03,-.19),(.2,-.20)]):
            c['position']=[x,y,.88]
    if 'toy' in i:
        import mujoco as m
        from scipy.spatial.transform import Rotation
        for c in cs:
            if '/toys/' not in c['xml_path']:continue
            mo=m.MjModel.from_xml_path(os.path.join(os.environ['VLABENCH_ROOT'],'assets',c['xml_path']))
            d=m.MjData(mo);m.mj_forward(mo,d)
            v=np.vstack([mo.mesh_vert[mo.mesh_vertadr[j]:mo.mesh_vertadr[j]+mo.mesh_vertnum[j]]@d.geom_xmat[k].reshape(3,3).T+d.geom_xpos[k] for k,j in enumerate(mo.geom_dataid) if mo.geom_contype[k] or mo.geom_conaffinity[k]])
            c['position'][2]=float(.761-Rotation.from_quat(np.roll(c['orientation'],-1)).apply(v)[:,2].min())
    goal=sc['conditions']['contain']
    sc.update(target_entity=goal['entities'][0],target_container=goal['container'])
    env=create_environment(i.split('/')[1],simulator_seed=512,episode_config={'task':sc})
    try:
        p=env.physics
        p.step(500)
        saved=env.task.save(p)['task']
        return dict(scene=saved,image=base64.b64encode(cv2.imencode('.png',p.render(256,256,camera_id=0)[:,:,::-1])[1]).decode())
    finally:env.close()
random.seed(512);np.random.seed(512)
for i,sc in cases.items():
    if "toy" not in i:continue
    try: print('ROW '+json.dumps(dict(i=i,**repair(i,sc)),default=lambda x:x.tolist()))
    except Exception: traceback.print_exc()

