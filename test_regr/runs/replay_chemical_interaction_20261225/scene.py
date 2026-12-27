"""Recreate native resets and test the original and raised inversion poses in context."""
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
            output=[]
            for feed in case["feeds"]:
                tube=entities[feed]
                assert tube.get_solution()==feed
                body=tube.mjcf_model.worldbody
                sid=int(p.bind(body).element_id)
                j=model.body_jntadr[sid]
                assert j>=0 and int(model.jnt_type[j])==0
                q=model.jnt_qposadr[j]
                top=int(p.bind(body.find("site","top_site")).element_id)
                parts=model.body_rootid[model.geom_bodyid]
                source=parts==model.body_rootid[sid]
                receiver=parts==model.body_rootid[fid]
                sol,=[i for i in np.flatnonzero(source) if model.geom_dataid[i]>=0
                      and model.mesh(model.geom_dataid[i]).name.endswith("/solution")
                      and (model.geom_contype[i] or model.geom_conaffinity[i])]
                for height in (.155,FLASK_HEIGHT_M):
                    d=mj.MjData(model)
                    d.mocap_pos[:]=p.data.mocap_pos
                    d.mocap_quat[:]=p.data.mocap_quat
                    d.qpos[:]=p.data.qpos
                    d.qpos[q+3:q+7]=[0,1,0,0]
                    mj.mj_forward(model,d)
                    d.qpos[q:q+3]+=d.xpos[fid]+[0,0,height]-d.site_xpos[top]
                    mj.mj_forward(model,d)
                    hits=[]
                    for c in d.contact:
                        a,b=map(int,c.geom)
                        if source[b]:a,b=b,a
                        if source[a] and not source[b]:
                            hits.append((bool(receiver[b]),a==sol,float(c.dist)))
                    bottom=int(p.bind(body.find("site","bottom_site")).element_id)
                    fixture=qualify_flask(model,d,sid,fid,top,bottom) if height==FLASK_HEIGHT_M else None
                    output.append(dict(feed=feed,height=height,fixture=fixture,mouth=d.site_xpos[top].tolist(),
                        direct_solution_hits=sum(r and s for r,s,_ in hits),
                        receiver_hits=sum(r for r,_,_ in hits),other_hits=sum(not r for r,_,_ in hits),
                        minimum_distance=min((dist for _,_,dist in hits),default=None)))
            return dict(episode=case["episode"],reset=reset,observations=output)
        finally:
            env.close()
            gc.collect()

def main(cases):
    print("PID",os.getpid(),file=sys.stderr)
    with mp.get_context("fork").Pool(6,maxtasksperchild=10) as pool:
        for i,result in enumerate(pool.imap_unordered(run,cases)):
            print("ROW "+json.dumps(result,allow_nan=False,default=lambda v:v.item()),flush=True)
            print("done",i+1,file=sys.stderr,flush=True)



