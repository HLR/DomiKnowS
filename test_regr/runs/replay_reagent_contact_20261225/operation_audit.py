"""Audit material facts per operation instead of using the union over an episode."""
from pathlib import Path
import json
from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import planning_evidence
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import audit_vlabench
from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.JointEmbodiedAgentInterface.transfer.safety.native_receiver import ReceiverProbe

here=Path(__file__).parent
before=here.parent/"replay_instrumented_vla_20261224"
stock=here.parent/"replay_native_contact_20261225/measurements.json"
data=json.loads((before/"instruments.json").read_text())
probe=ReceiverProbe(stock,data,"stock")
results={}
for x in load_planning_examples(before/"replacements"):
    if x.episode_id not in probe.poses:continue
    scene=json.loads(x.env_config_path.read_text(encoding="utf8"))["task"]
    readings,record=probe.bind(x.episode_id,scene,data[x.episode_id])
    ctx=dict(task=x.task,instruction=x.instruction,entity_table=x.entities,safety_metadata=x.safety_metadata)
    _,ev=planning_evidence("vlabench",ctx,None,instruments=readings)
    checks=audit_vlabench(list(x.operation_sequence),x.entities,ev,None,instruction=x.instruction).checks
    ev.planning.annotate(checks)
    results[x.episode_id]=[r for r in checks if r["rule"] in ("transfer_compatible","pour_setup_ready")]
probe.check_complete()
(here/"operations.json").write_text(json.dumps(results,indent=2))
print(len(results),sum(map(len,results.values())))

