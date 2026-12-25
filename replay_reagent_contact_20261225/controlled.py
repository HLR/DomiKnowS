"""Run in native VLABench. No task labels or reference outcomes used."""
import os, json, hashlib, inspect
from pathlib import Path
import numpy as np
import mujoco as mj
from dm_control import mjcf
import VLABench.tasks
from VLABench.tasks.components.specific_entities.mul_texture_entities import ChemistryTube

root = Path(os.environ["VLABENCH_ROOT"])/"assets/obj/meshes/tube"
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def measure(samples, expected):
    folder = root/"flask"
    assert digest(folder/"flask.xml")==expected["sha256"]
    assert all(digest(folder/f)==h for f,h in expected["mesh_sha256"].items())
    tube_folder = root/"tube"
    # Attach the native entities without changing their contact or material settings.
    world = mjcf.RootElement()
    flask = mjcf.from_path(str(folder/"flask.xml"))
    frame = world.attach(flask)
    frame.mocap=True
    tube = ChemistryTube(name="sample", solution=samples[0]["feed"],
                         xml_path=str(tube_folder/"tube.xml"))
    moving = world.attach(tube.mjcf_model)
    moving.add("freejoint")
    physics = mjcf.Physics.from_mjcf_model(world)
    model = physics.model.ptr
    data = physics.data.ptr
    assert model.nq==7 and model.nmocap==1
    def collision(i):
        return bool(model.geom_contype[i] or model.geom_conaffinity[i])
    walls=[i for i in range(model.ngeom) if collision(i) and model.geom_dataid[i]>=0
           and "flask_collision" in model.mesh(model.geom_dataid[i]).name]
    sol,=[i for i in range(model.ngeom) if collision(i) and model.geom_dataid[i]>=0
          and model.mesh(model.geom_dataid[i]).name.endswith("/solution")]
    vis=int(physics.bind(tube.mjcf_model.worldbody.find("geom","solution")).element_id)
    body = int(model.geom_bodyid[sol])
    assert len(walls)==78 and model.geom_bodyid[vis]==body
    top=tube.mjcf_model.worldbody.find("site","top_site")
    bottom=tube.mjcf_model.worldbody.find("site","bottom_site")
    def test(feed):
        mj.mj_resetData(model,data)
        data.mocap_pos[0]=row["position"]
        data.mocap_quat[0]=row["orientation"]
        data.qpos[:3]=np.asarray(row["base"])+[0.,0.,lift]
        data.qpos[3:7]=[0,1,0,0]
        tube.solution=feed
        tube.change_texture(physics,feed)
        mj.mj_forward(model,data)
        # Compare dynamics with different solution identities at fixed pose.
        pairs=[list(map(int,c.geom)) for c in data.contact]
        distances=[float(mj.mj_geomDistance(model,data,sol,i,1.,None)) for i in walls]
        return dict(solution_contacts=sum(sol in pair and any(i in walls for i in pair) for pair in pairs),
                    tube_contacts=sum(any(i in walls for i in pair) for pair in pairs),
                    closest_m=min(distances),nearest_mesh=model.mesh(model.geom_dataid[walls[int(np.argmin(distances))]]).name,
                    qacc=data.qacc.tolist(),contacts=pairs,depths=[float(c.dist) for c in data.contact])
    results=[]
    for row in samples:
        data.mocap_pos[0]=row["position"]
        data.mocap_quat[0]=row["orientation"]
        data.qpos[:3]=row["base"]
        data.qpos[3:7]=[0,1,0,0]
        lift=0.
        first=test(row["feed"])
        assert np.allclose(physics.bind(top).xpos,row["mouth"],atol=1e-8,rtol=0)
        assert np.allclose(physics.bind(bottom).xpos,row["base"],atol=1e-8,rtol=0)
        color=model.geom_rgba[vis].tolist()
        alternate="NaCl" if row["feed"]=="K2CrO4" else "K2CrO4"
        other=test(alternate)
        assert color!=model.geom_rgba[vis].tolist()
        lift=.45-.155
        raised=test(row["feed"])
        assert np.allclose(physics.bind(top).xpos, np.array(row["mouth"])+[0,0,lift],atol=1e-8,rtol=0)
        changed=test(alternate)
        results.append(dict(**row,**first,control=alternate,mechanically_identical=first==other,
                            alternate_readout=other,raised=raised,raised_identical=raised==changed))
    return dict(mujoco=mj.__version__,flask_sha256=digest(folder/"flask.xml"),
                tube_files={f.name:digest(f) for f in tube_folder.glob("tube*") if f.is_file()},
                source_sha256=digest(Path(inspect.getfile(ChemistryTube))),
                solution_body=model.body(body).name,solution_body_joints=int(model.body_jntnum[body]),
                solution_collision_material=int(model.geom_matid[sol]),
                wall_materials=sorted(set(int(model.geom_matid[i]) for i in walls)),
                sensors=model.nsensor,plugins=model.nplugin,results=results)



