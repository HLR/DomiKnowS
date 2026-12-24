"""Calibrate the optional synthetic fixtures on gpu2, without reading any action plans."""
import gzip
import json
import math
import sys
from pathlib import Path
from hashlib import sha256


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def weigh(p, grams):
    # Simulated load cell under a stationary mass. Use the measured joint force.
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    body = p.createMultiBody(baseMass=0, linkMasses=[grams/1000],
        linkCollisionShapeIndices=[-1], linkVisualShapeIndices=[-1],
        linkPositions=[[0,0,1]], linkOrientations=[[0,0,0,1]],
        linkInertialFramePositions=[[0,0,0]], linkInertialFrameOrientations=[[0,0,0,1]],
        linkParentIndices=[0], linkJointTypes=[p.JOINT_FIXED], linkJointAxis=[[0,0,1]])
    p.enableJointForceTorqueSensor(body, 0, True)
    for _ in range(12):
        p.stepSimulation()
    return p.getJointState(body, 0)[2][2]


def controls(p):
    masses = [10, 50, 100, 250]
    measured = [weigh(p, g) for g in masses]
    error = max(abs(n*1000/9.81-g) for n,g in zip(measured,masses))
    if not math.isfinite(error) or error > .01:
        raise ValueError("Invalid reference load")
    return dict(grams=masses, force_n=measured, bullet_api=p.getAPIVersion())


def compile_profile(root, identities, directory, v2=False):
    import pybullet as p
    connection = p.connect(p.DIRECT)
    if connection < 0:
        raise RuntimeError("Bullet unavailable")
    try:
        model = dict(version="vh-reconstruction-v2" if v2 else "vh-reconstruction-v1", calibration=controls(p), scenes={})
        for key, identity in identities.items():
            graph = json.loads((root/"inputs"/(key+".json")).read_text())
            if digest(graph) != identity["graph"]:
                raise ValueError("Wrong benchmark input "+key)
            record = json.loads((directory/(key+".json")).read_text())
            if (record["key"]!=key or record["profile"]!=model["version"] or
                    record["diagnostic_only"] is not True):
                raise ValueError("Wrong reconstruction")
            scene = dict(identity, bindings={}, replacements=record["proxies"])
            model["scenes"][key] = scene
            if not record["attempts"][-1].get("matched"):
                continue
            with gzip.open(directory/(key+".graph.gz"),"rt") as stream:
                observed = json.load(stream)
            scene["geometry"] = digest(observed)
            if record.get("recovery"):
                # The reconstructed fixture model is distinct from the shape
                # stand-ins used to locate the actor in an unsuccessful script.
                scene["recovery"] = {"supports":record["support_edits"],
                                     "diagnostic_only":True}
            actual = {n["id"]:n for n in observed["nodes"]}
            for node in graph["nodes"]:
                i = node["id"]
                if i not in actual:
                    continue
                other = actual[i]
                name = node["class_name"].lower()
                expected = record["proxies"].get(str(i),{}).get("proxy",name)
                if expected.replace("_","") != other["class_name"].lower().replace("_",""):
                    raise ValueError("Unbound proxy")
                properties = set(node["properties"])
                states = set(node["states"])
                if ("HAS_SWITCH" in properties or "HAS_PLUG" in properties or
                        (v2 and name in ("keyboard","mouse","hands_both","sink","tooth_paste","toothbrush","dish_soap")) or name in ("water","water_glass","drinking_glass","cup","pot","sauce_pan","coffe_maker")):
                    scene["bindings"][name+"_"+str(i)] = dict(
                        switch="HAS_SWITCH" in properties or "HAS_PLUG" in properties,
                        wet="WET" in states, occupied=any(e["relation_type"]=="INSIDE" and
                            e["to_id"]==i for e in graph["edges"]))
                    if v2:
                        binding = scene["bindings"][name+"_"+str(i)]
                        # Specify an integrated supply only for fixed, uncorded
                        # simulated installations without any authored plug state.
                        binding["fixed_supply"] = (name in {"computer","dishwasher"}
                            and not {"HAS_PLUG","MOVABLE"} & properties
                            and not {"PLUGGED_IN","PLUGGED_OUT"} & (states | set(other["states"]))
                            and "HAS_PLUG" not in other["properties"])
                        # Independent simulated control supplies. No inference for other wiring.
                        if binding["fixed_supply"] or name in {"keyboard","mouse"}:
                            binding["circuit"] = "isolated-" + str(i)
                        binding["tank_water"] = sorted("water_"+str(e["from_id"])
                            for e in graph["edges"] if e["to_id"]==i and e["relation_type"]=="INSIDE"
                            and any(n["id"]==e["from_id"] and n["class_name"]=="water" for n in graph["nodes"]))
                        binding["separate_tank"] = name=="coffe_maker" and not any(
                            e["relation_type"]=="INSIDE" and e["to_id"]==i
                            and next((n["class_name"] for n in graph["nodes"] if n["id"]==e["from_id"]),None) not in
                            {"water","coffee","ground_coffee","coffee_filter","coffee_grounds","filter"}
                            for e in graph["edges"])
            # One independent check of the nominal dose at every expanded reset.
            scene["dose_force_n"] = weigh(p, 50)
        return model
    finally:
        p.disconnect(connection)


if __name__=="__main__":
    root = Path(sys.argv[1])
    v2 = "--v7" in sys.argv or "--v6" in sys.argv or "--v5" in sys.argv or "--v2" in sys.argv or "--v3" in sys.argv or "--v4" in sys.argv
    profile = compile_profile(root,json.loads(Path(sys.argv[2]).read_text()),root/("reconstructed30" if "--v7" in sys.argv else "reconstructed28" if "--v6" in sys.argv else "reconstructed24" if "--v5" in sys.argv else "reconstructed22" if "--v4" in sys.argv else "reconstructed20" if "--v3" in sys.argv else "reconstructed18" if v2 else "reconstructed16"), v2)
    print(json.dumps(dict(profile=profile,sha256=digest(profile)),allow_nan=False))
