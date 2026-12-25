"""Re-meter both doses using the corrected native poses, preserving historical captures."""
import json
from pathlib import Path
from domiknows.embodiedAgent.native_readings import pour_record, original_reset
from test_regr.JointEmbodiedAgentInterface.transfer.safety.aqueous import assess
from test_regr.JointEmbodiedAgentInterface.transfer.safety.instrumented_pour import metered_flow, MODEL

here=Path(__file__).parent
before=here.parent/"replay_instrumented_vla_20261224"
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

data=read(before/"instruments.json")
rows=[json.loads(line[4:]) for line in (here/"capture.log").read_text().splitlines() if line.startswith("ROW ")]
assert len(rows)==len(set(r["episode"] for r in rows))==100
for row in rows:
    episode=row["episode"]
    folder=before/"replacements"/episode
    scene=read(folder/"env_config/env_config.json")["task"]
    plan=read(folder/"output/operation_sequence.json")["skill_sequence"]
    inst=data[episode]
    assert original_reset(scene)==row["reset"]==inst["scene_sha256"]
    fill=inst["initial_fill_ml"]
    fresh=[]
    for j,old in enumerate(inst["pours"]):
        low,high=row["observations"][2*j:2*j+2]
        assert low["receiver_hits"]>0 and high["receiver_hits"]==high["other_hits"]==0
        assert old["subject"]==low["feed"]==high["feed"]
        t=high["fixture"]
        dt=t["dt"]
        times=[j*dt for j in range(1+round(.5/dt))]
        frame=dict(mouth=t["mouth"],receiver=t["receiver"],inverted=t["mouth"][2]<t["base"][2])
        flow=metered_flow([dict(frame,time=x) for x in times],MODEL["charge_ml"],fill)
        assert flow["delivered_ml"]>0 and flow["overflow_ml"]==flow["off_target_ml"]==0
        samples=[dict(time_s=time,fill_ml=value,delivered_ml=dose,capacity_ml=MODEL["capacity_ml"],
                      clearance_m=t["clearance"]) for time,value,dose in
                 [(0.,fill,0.),(times[-1],flow["fill_after_ml"],flow["delivered_ml"])]]
        record=pour_record(scene,plan[:old["operation"]],old["subject"],old["destination"],samples,
                           provenance="MuJoCo 450 mm stationary fixture + metered flow model",
                           error_ml=1e-5,clearance_error_m=1e-5,max_relative_speed_m_s=0.)
        assert record["prefix_sha256"]==old["prefix_sha256"]
        fresh.append(dict(record,fixture=t))
        fill=flow["fill_after_ml"]
    inst.update(pours=fresh,interaction_model="aqueous-v1")
    assess(scene,inst,plan)
(here/"instruments.json").write_text(json.dumps(data,indent=2))
print("Verified and re-metered",len(rows),"chemistry resets")

