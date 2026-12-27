"""Run in the VLABench environment. No plan, goal or reward inputs."""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compile_probe(xml, assets, coated):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    world.find("body").set("mocap", "true")
    if coated:
        # A separate counterfactual surface specification, never a measurement
        # of the unmodified model. Use user data, not a visual material.
        for geom in world.findall(".//geom[@class='collision']"):
            geom.set("user", "1")
        ET.SubElement(ET.SubElement(root, "custom"), "text", name="surface_1", data="modeled-PFA")
    probe = ET.SubElement(world, "body", name="probe")
    ET.SubElement(probe, "freejoint")
    ET.SubElement(probe, "geom", name="tracer", type="sphere", size="0.002")
    ET.SubElement(root, "option", timestep="0.0005")
    spec = ET.tostring(root)
    return mj.MjModel.from_xml_string(spec.decode(), assets), sha(spec)


def trial(model, pose, height):
    data = mj.MjData(model)
    data.mocap_pos[0] = pose["position"]
    data.mocap_quat[0] = pose["orientation"]
    # Previous metering jig centered 155 mm above the receiver origin.
    data.qpos[:3] = data.mocap_pos[0] + [0, 0, height]
    tracer = model.geom("tracer").id
    for step in range(1000):
        mj.mj_step(model, data)
        hits = []
        for c in data.contact:
            if tracer not in c.geom:
                continue
            geom = int(c.geom[0] if c.geom[1] == tracer else c.geom[1])
            tag = int(model.geom_user[geom, 0]) if model.nuser_geom else None
            hits.append(
                {
                    "geom": geom,
                    "mesh": model.mesh(model.geom_dataid[geom]).name,
                    "tag": tag,
                    "point_m": c.pos.tolist(),
                }
            )
        if hits:
            return {"step": step, "hits": hits}
    return {"step": None, "hits": []}


def measure(poses, expected, height):
    folder = Path(os.environ["VLABENCH_ROOT"]) / "assets/obj/meshes/tube/flask"
    xml = (folder / "flask.xml").read_bytes()
    assets = {name: (folder / name).read_bytes() for name in expected["mesh_sha256"]}
    if sha(xml) != expected["sha256"] or any(
        sha(blob) != expected["mesh_sha256"][name] for name, blob in assets.items()
    ):
        raise ValueError("Native assets differ from audited flask")
    stock = mj.MjModel.from_xml_path(str(folder / "flask.xml"))
    collisions = np.flatnonzero(stock.geom_contype | stock.geom_conaffinity)
    result = {
        "xml_sha256": sha(xml),
        "mujoco": mj.__version__,
        "mesh_count": len(assets),
        "collisions": len(collisions),
        "stock_material_ids": sorted(set(stock.geom_matid[collisions].tolist())),
        "stock_user_fields": stock.nuser_geom,
        "stock_text_fields": stock.ntext,
    }
    for variant in ("stock", "coated"):
        model, digest = compile_probe(xml, assets, variant == "coated")
        result[variant] = {
            "spec_sha256": digest,
            "text": bytes(model.text_data).rstrip(b"\0").decode(),
            "trials": {key: trial(model, pose, height) for key, pose in poses.items()},
        }
    return result


def export(poses, expected, height):
    print(json.dumps(measure(poses, expected, height), allow_nan=False))
