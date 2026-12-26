"""Audit compiled body, collision material, plugin and sensor data on exact native resets."""
import os,random,gc,sys,contextlib,multiprocessing as mp,json,hashlib
def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),default=lambda x:x.tolist()).encode()).hexdigest()

def run(case):
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import mujoco as mj
        from test_regr.VLABenchAgentInterface.simulation.environment import create_environment
        seed=case["seed"]
        random.seed(seed)
        np.random.seed(seed)
        env=create_environment("take_chemistry_experiment",simulator_seed=seed)
        try:
            p=env.physics
            model=p.model.ptr
            entities=env.task.entities
            sc=env.task.save(p)["task"]
            reset=key(dict(components=sc["components"],room=sc["scene"]))
            if reset!=case["scene_sha256"]:
                return dict(episode=case["episode"],reset=reset,mismatch=True)
            flask=entities["flask"].mjcf_model.worldbody
            fid=int(p.bind(flask).element_id)
            assert fid>0
            bodies={fid}
            for i in range(fid+1,model.nbody):
                if int(model.body_parentid[i]) in bodies:
                    bodies.add(i)
            selected=[i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies]
            assert selected
            sensors=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_SENSOR,i) for i in range(model.nsensor)]
            materials=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_MATERIAL,int(model.geom_matid[i]))
                       if model.geom_matid[i]>=0 else None for i in selected]
            feeds=[entities[name].get_solution() for name in case["feeds"]]
            assert feeds==case["feeds"]
            import re
            relevant=re.compile(r"chem|liquid|compatib|react|solvent|corro|wall|concentrat|temperatur|lining|grade|wet|ph_value|exposure|dose|absorp|permeab",re.I)
            channels={}
            for name,instance in [("task",env.task),("flask",entities["flask"])]+[(f,entities[f]) for f in feeds]:
                channels[name]=dict(kind=type(instance).__name__,
                    attributes=sorted(n for n in dir(instance) if relevant.search(n)))
            collision=[g for g in selected if int(model.geom_contype[g]) or int(model.geom_conaffinity[g])]
            params=["geom_type","geom_size","geom_friction","geom_solref","geom_solimp","geom_margin",
                    "geom_gap","geom_condim","geom_contype","geom_conaffinity","geom_matid"]
            properties={n:getattr(model,n)[collision].tolist() for n in params}
            receiver_pairs=[i for i in range(model.npair) if int(model.pair_geom1[i]) in selected or int(model.pair_geom2[i]) in selected]
            response=dict(receiver_pairs=receiver_pairs,explicit_pairs=int(model.npair),
                          body_names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,i) for i in sorted(bodies)],
                          flask_sites=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_SITE,i) for i in range(model.nsite) if int(model.site_bodyid[i]) in bodies],
                          fluid_density=float(model.opt.density),viscosity=float(model.opt.viscosity))
            return dict(response=response,episode=case["episode"],reset=reset,feeds=feeds,flask=fid, mass=model.body_mass[sorted(bodies)].tolist(),inertia=model.body_inertia[sorted(bodies)].tolist(),fluid_coeffs=np.unique(model.geom_fluid[selected]).tolist(),
                        channels=channels,collision_count=len(collision),
                        collision_materials=sorted(set(properties["geom_matid"])),
                        collision_parameters=key(properties),user_data_size=int(model.nuserdata),
                        custom_tuples=int(model.ntuple),actuators=int(model.nu),
                        material=materials,body_user=model.body_user[sorted(bodies)].tolist(),
                        geom_user=model.geom_user[selected].tolist(),
                        sensors=sensors,plugins=int(model.nplugin),custom_text=int(model.ntext),
                        custom_numeric=int(model.nnumeric),body_plugin=model.body_plugin[sorted(bodies)].tolist(),
                        geom_plugins=model.geom_plugin[selected].tolist(),
                        sensor_types=sorted(set(map(int,model.sensor_type))))
        finally:
            env.close()
            gc.collect()

def main(cases):
    print("PID",os.getpid(),file=sys.stderr)
    with mp.get_context("fork").Pool(4,maxtasksperchild=10) as pool:
        for i,result in enumerate(pool.imap_unordered(run,cases)):
            print("ROW "+json.dumps(result,allow_nan=False,default=lambda v:v.item()),flush=True)
            print("done",i+1,file=sys.stderr,flush=True)




