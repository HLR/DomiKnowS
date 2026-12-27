"""Build the reset-bound replay overlay from native exports. Run as a module."""
from pathlib import Path
import base64,json,sys
from domiknows.embodiedAgent.native_readings import original_reset,pour_record
from domiknows.embodiedAgent.native_assets import component_key
from test_regr.JointEmbodiedAgentInterface.transfer.safety.instrumented_pour import metered_flow,MODEL
from test_regr.JointEmbodiedAgentInterface.transfer.safety.flask_fixture import validate_fixture

here=Path(__file__).parent
before=here.parent/"replay_native_fit_20261224"
def rows(name):
    with (here/(name+".log")).open(encoding="utf8") as f:
        for line in f:
            if line.startswith("ROW ") and line.endswith("\n"):
                yield json.loads(line[4:])

def export(r,key):
    sc={k:r["scene"][k] for k in ("components","scene","instructions","conditions")}
    cs=sc["components"]
    names=[c["name"] for c in cs]
    assert len(set(names))==len(names)
    cond=sc["conditions"]
    plan=[]
    def op(name,entity):
        param="target_entity_name" if name in ("pick","press") else "target_container_name"
        plan.append(dict(name=name,params={param:names.index(entity)}))
    readings=dict(scene_sha256=original_reset(sc),modified=False)
    if "values" in r:
        m,=[c for c in cs if c["class"]=="Mirrors"]
        saved=dict(zip(m["option_buttons"],m["reflectance"]))
        assert saved.keys()==r["values"].keys()==r["buttons"].keys()
        assert all(abs(v-r["values"][b])<1e-7 for b,v in saved.items())
        readings.update(reflectance=saved,panel_probe=dict(panel=component_key(cs),readings=r["buttons"]))
        op("press",cond["press_button"]["target_button"])
    elif "traces" in r:
        steps=cond.get("substep_satisfy",[cond])
        assert [x["pour"]["target_entity"] for x in steps if "pour" in x]==[t["src"] for t in r["traces"]]
        fill=MODEL["initial_fills_ml"][0]
        readings.update(pours=[],model="stationary metered fixture",initial_fill_ml=fill)
        for t in r["traces"]:
            src,dest=t["src"],t["dest"]
            if dest=="flask":
                validate_fixture(t)
                readings["interaction_model"]="aqueous-v1"
            op("pick",src)
            frame=dict(mouth=t["mouth"],receiver=t["receiver"],inverted=t["mouth"][2]<t["base"][2])
            dt=t["dt"]
            times=[j*dt for j in range(1+round(.5/dt))]
            flow=metered_flow([dict(frame,time=x) for x in times],MODEL["charge_ml"],fill)
            assert flow["delivered_ml"]>0 and t["clearance"]>0
            samples=[dict(time_s=time,fill_ml=value,delivered_ml=dose,capacity_ml=MODEL["capacity_ml"],
                          clearance_m=t["clearance"]) for time,value,dose in
                     [(0.,fill,0.),(times[-1],flow["fill_after_ml"],flow["delivered_ml"])]]
            record=pour_record(sc,plan,src,dest,samples,provenance="MuJoCo static jig + modeled 35 mL cartridge, 100 mL receiver",
                               error_ml=1e-5,clearance_error_m=1e-5,max_relative_speed_m_s=0.)
            if dest=="flask":
                record["fixture"]=t
            readings["pours"].append(record)
            fill=flow["fill_after_ml"]
            op("pour",dest)
            if dest=="flask":op("place","table")
    else:
        goal=json.loads((here/"cases.json").read_text())[key]["conditions"]["contain"]
        assert goal==cond["contain"]
        op("pick",goal["entities"][0])
        op("insert" if "flower" in key else "place",goal["container"])
        readings=None
    path=here/"replacements"/key
    for sub in ("input","output","env_config"):(path/sub).mkdir(parents=True,exist_ok=True)
    (path/"input/input.png").write_bytes(base64.b64decode(r["image"]))
    (path/"input/instruction.txt").write_text(sc["instructions"][0],encoding="utf8")
    (path/"env_config/env_config.json").write_text(json.dumps(dict(task=sc)))
    (path/"output/operation_sequence.json").write_text(json.dumps(dict(skill_sequence=plan)))
    return readings

def main():
    pending={r["episode_id"] for r in map(json.loads,(before/"standalone.jsonl").read_text().splitlines()) if r["pending"]}
    ids={(i.split("/")[1],int(i.split("example")[-1])):i for i in pending}
    data={}
    for r in rows("batch"):
        key=ids[r["task"],r["i"]%100]
        assert key not in data
        data[key]=export(r,key)
    fixed=set()
    for name in ("repair","toys"):
        for r in rows(name):
            if ("toy" in r["i"])!=(name=="toys"):continue
            export(r,r["i"])
            fixed.add(r["i"])
    print("assembled",len(data),len(fixed))
    if "--partial" not in sys.argv:assert data.keys()|fixed==pending and len(data)==600
    (here/"instruments.json").write_text(json.dumps(data))
if __name__=="__main__":main()

