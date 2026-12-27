import os,random,json,base64,gc,sys,contextlib,multiprocessing as mp,traceback
if "qualify_flask" not in globals():  # Remote capture prepends the same module.
    from test_regr.JointEmbodiedAgentInterface.transfer.safety.flask_fixture import FLASK_HEIGHT_M, qualify_flask

def probe_panel(components):
    """Test all buttons in the saved pose. No selection, reward or answer input."""
    from dm_control import mjcf
    from VLABench.tasks.components.specific_entities.button import Button
    import numpy as np
    # This isolated touch probe only tests the actuator. A mirror is a
    # passive stimulus and its reflectance must be observed separately.
    if not components or any(c["class"] not in {"Button", "Table", "RandomGeom", "Mirrors"} for c in components):
        return {}
    model = mjcf.RootElement()
    buttons = {}
    for c in components:
        if c["class"] != "Button":
            continue
        if c.get("xml_path") or set(c) - {"name", "class", "position", "orientation", "xml_path"}:
            return {}
        button = Button(name=c["name"])
        frame = model.attach(button.mjcf_model)
        frame.pos, frame.quat = c["position"], c["orientation"]
        button._num_activated_steps = 0
        buttons[c["name"]] = button
        probe = model.worldbody.add("body", pos=np.array(frame.pos) + [0, 0, .034])
        probe.add("freejoint")
        probe.add("geom", type="sphere", size=[.01], mass=.05)
    if not buttons:
        return {}
    physics = mjcf.Physics.from_mjcf_model(model)
    traces = {name: [] for name in buttons}
    for _ in range(120):
        physics.step()
        for name, button in buttons.items():
            button.after_substep(physics, None)
            traces[name].append(float(physics.bind(button.touch_sensor).sensordata[0]))
    result = {}
    for name, button in buttons.items():
        values = traces[name]
        if button.is_pressed() and values[0] == 0 and np.isfinite(values).all():
            result[name] = [int(button.num_activated_steps), min(values[-11:]), max(values[-11:])]
    return result
def collect(env):
    import numpy as np, cv2,mujoco
    p=env.physics
    e=env.task.entities
    sc=env.task.save(p)['task']
    out=dict(scene=sc,image=base64.b64encode(cv2.imencode('.png',p.render(256,256,camera_id=0)[:,:,::-1])[1]).decode())
    if 'mirrors' in e:
        mirror=e['mirrors']
        m=mirror.mjcf_model
        out['buttons']=probe_panel(sc['components'])
        out['values']={}
        for i,b in enumerate(mirror.option_buttons):
            mat=m.find('material',f'reflectance_{i}')
            g,=[g for g in m.find('body',f'mirror_{i}').find_all('geom') if g.material in (mat,mat.name)]
            idx=int(p.model.geom_matid[int(p.bind(g).element_id)])
            assert idx>=0
            out['values'][b]=float(p.model.mat_reflectance[idx])
        return out
    model=p.model.ptr
    d=mujoco.MjData(model)
    d.mocap_pos[:]=p.data.mocap_pos
    d.mocap_quat[:]=p.data.mocap_quat
    out['traces']=[]
    for step in sc['conditions'].get('substep_satisfy',[sc['conditions']]):
        if 'above' not in step: continue
        src,dest=[step['above'][k] for k in ('target_entity','platform')]
        body=e[src].mjcf_model.worldbody
        top,base=[body.find('site',x+'_site') for x in ('top','bottom')]
        sid,rid=[int(p.bind(e[n].mjcf_model.worldbody).element_id) for n in (src,dest)]
        j=model.body_jntadr[sid]
        if j<0 or int(model.jnt_type[j])!=0 or top is None or base is None:
            out['traces'].append(dict(src=src,dest=dest,error=str((sid,j,str(top),str(base)))))
            continue
        ia,ib=[int(p.bind(x).element_id) for x in (top,base)]
        q=model.jnt_qposadr[j]
        d.qpos[:]=p.data.qpos
        d.qpos[q+3:q+7]=[0,1,0,0]
        mujoco.mj_forward(model,d)
        # A flask neck extends above the virtual rim used for flat cookware.
        height = FLASK_HEIGHT_M if dest=="flask" else .155
        d.qpos[q:q+3]+=d.xpos[rid]+[0,0,height]-d.site_xpos[ia]
        mujoco.mj_forward(model,d)
        if dest=="flask":
            out["traces"].append(dict(src=src,dest=dest,**qualify_flask(model,d,sid,rid,ia,ib)))
            continue
        mouth=d.site_xpos[ia]
        rim=d.xpos[rid]+[0,0,.035]
        pts=np.linspace(mouth,rim,61)
        mask=(model.geom_contype!=0)|(model.geom_conaffinity!=0)
        for n in (src,dest,'dishes' if dest.startswith('pan') else dest):
            if n in e:
                b=int(p.bind(e[n].mjcf_model.worldbody).element_id)
                mask &= model.body_rootid[model.geom_bodyid]!=model.body_rootid[b]
        local=np.einsum('pgi,gij->pgj',pts[:,None]-d.geom_xpos[mask],d.geom_xmat[mask].reshape(-1,3,3))
        box=model.geom_aabb[mask]
        clearance=float(np.linalg.norm(np.maximum(abs(local-box[:,:3])-box[:,3:],0),axis=-1).min())-.001-.002
        out['traces'].append(dict(src=src,dest=dest,clearance=clearance,mouth=mouth.tolist(),base=d.site_xpos[ib].tolist(),receiver=d.xpos[rid].tolist(),dt=model.opt.timestep))
    return out
def run(i):
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        from test_regr.VLABenchAgentInterface.simulation.environment import create_environment
        task=['reflection_qa','take_chemistry_experiment','add_condiment','add_condiment_common_sense','add_condiment_semantic','add_condiment_spatial'][i//100]
        for attempt in range(3):
            env=None
            try:
                seed=246000+i+attempt*1000
                random.seed(seed);np.random.seed(seed)
                env=create_environment(task,simulator_seed=seed)
                return json.dumps(dict(i=i,task=task,seed=seed,**collect(env)),default=lambda x:x.tolist(),allow_nan=False)
            except Exception:
                traceback.print_exc()
            finally:
                if env: env.close()
                gc.collect()
        return json.dumps(dict(i=i,error=True))
if __name__=='__main__':
    print('PID',os.getpid(),file=sys.stderr)
    with mp.get_context('fork').Pool(14,maxtasksperchild=12) as pool:
        for k,r in enumerate(pool.imap_unordered(run,[100*t+j for j in range(100) for t in range(6)])):
            print('ROW '+r,flush=True)
            print('done',k+1,file=sys.stderr,flush=True)

