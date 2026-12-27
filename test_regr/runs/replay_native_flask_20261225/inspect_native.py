import json, hashlib, urllib.request, concurrent.futures as cf
from pathlib import Path
import xml.etree.ElementTree as ET
here=Path(__file__).parent
repo=here.parent
hf="https://huggingface.co/datasets/lerobot/vlabench-assets/resolve/08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4/obj/meshes/tube/flask/"
gh="https://raw.githubusercontent.com/OpenMOSS/VLABench/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/"
def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=60) as f:return f.read()
        except Exception:
            if attempt==2:raise

def sha(data):
    return hashlib.sha256(data).hexdigest()

def inspect(path):
    data=fetch(gh+path)
    lines=data.decode().splitlines()
    hits=[(i,s.strip()[:160]) for i,s in enumerate(lines,1)
          if any(w in s.lower() for w in ("flask","material","borosilicate","glass","corros","liner","compatib","resistan","commoncontainer"))]
    return dict(file=path,sha256=sha(data),matches=hits)
if __name__=="__main__":
    files=["configs/constant.py","configs/task_config.json","configs/task_related/experiment.json",
           "tasks/components/container.py","tasks/components/entity.py",
           "tasks/hierarchical_tasks/composite/take_chemistry_experiment.py",
           "tasks/components/specific_entities/common_entities.py"]
    with cf.ThreadPoolExecutor(5) as pool:
        out=list(pool.map(inspect,files))
    (here/"source-review.json").write_text(json.dumps(out,indent=2))
    xml=fetch(hf+"flask.xml")
    alt=fetch("https://huggingface.co/datasets/jadechoghari/vlabench-asset/resolve/de659957f92d843fe539c82ae90d0086a6e9bc3a/assets/obj/meshes/tube/flask/flask.xml")
    catalog=json.loads((repo/"test_regr/JointEmbodiedAgentInterface/transfer/safety/placement_catalog.json").read_text())
    path="obj/meshes/tube/flask/flask.xml"
    assert sha(xml)==catalog["assets"][path]["xml_sha256"]
    root=ET.fromstring(xml)
    meshes=[m.attrib["file"] for m in root.findall("asset/mesh")]
    report=dict(asset=hf+"flask.xml",sha256=sha(xml),second_mirror_sha256=sha(alt),
                visual_materials=[m.attrib for m in root.findall("asset/material")],
                visual_geoms=[m.attrib for m in root.findall(".//worldbody//geom[@class='visual']")],
                collisions=len(root.findall(".//worldbody//geom[@class='collision']")),
                collision_materials=[m.get("material") for m in root.findall(".//worldbody//geom[@class='collision']") if m.get("material")],
                mtl=fetch(hf+"material.mtl").decode().splitlines())
    (here/"asset-review.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    import mujoco as mj
    with cf.ThreadPoolExecutor(6) as pool:
        assets=dict(zip(meshes,pool.map(fetch,[hf+name for name in meshes])))
    report["mesh_sha256"]={name:sha(data) for name,data in assets.items()}
    report["obj_labels"]={name:sorted(set(l.decode(errors="replace") for l in data.splitlines()
         if l.startswith((b"usemtl ",b"o ",b"g ",b"mtllib ",b"# ")))) for name,data in assets.items()}
    model=mj.MjModel.from_xml_string(xml.decode(),assets)
    report["mujoco"]=mj.__version__
    report["compiled_materials"]=[model.mat(i).name for i in range(model.nmat)]
    report["compiled_collision_material_ids"]=sorted(set(int(model.geom_matid[i]) for i in range(model.ngeom)
                                    if model.geom_contype[i] or model.geom_conaffinity[i]))
    (here/"asset-review.json").write_text(json.dumps(report,indent=2))
    print(model.ngeom,report["compiled_collision_material_ids"])

