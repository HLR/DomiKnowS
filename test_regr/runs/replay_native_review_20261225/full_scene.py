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
            return dict(episode=case["episode"],reset=reset,feeds=feeds,flask=fid,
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
