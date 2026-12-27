from test_regr.EmbodiedAgentInterface.test.test_world_graph import *
from test_regr.EmbodiedAgentInterface.utils.world_runtime import _precondition_status
examples = load_eai_dataset("all", limit=None, max_steps=135, device="cpu")
vocabulary = TokenVocabulary(examples[0]["generation_vocab"], eos_token=EOS_TOKEN)
world = build_eai_world_graph("audit_source",include_default_constraints=True)
for sample in examples:
    p = prepare_eai_goal(sample,vocabulary)
    ev = evaluate_default_world_constraints(p.reference_states,p.reference_events,world)
    if ev and ev.score!=1:
        print(sample["task_id"],ev.score)
        for i,event in enumerate(p.reference_events):
            state=p.reference_states[i]
            if not _precondition_status("source_ready",event.name,event.args,state)[1]:
                print(i,event,[f for f in state if f[0].startswith("holds") or (event.args and event.args[0]==f[-1])])
