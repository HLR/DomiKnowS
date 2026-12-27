"""Evaluate failed references clause by clause with the published initial scene and TL."""
from pathlib import Path
import json
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
from test_regr.EmbodiedAgentInterface import observed_reward as goal
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import _resting

root=Path(__file__).parent
before=json.loads((root/"cases.json").read_text())
rows=load_eai_dataset("all",max_steps=135,repaired_references=True)
world=build_eai_world_graph("independent_goals",include_default_constraints=True)

def evaluate(key, text, tokens, native):
    sample=dict(before[key],scene_key=key,tl_goal=text,native_support_reset=native)
    g=goal.prepare_observed_eai_goal(sample,world_bundle=world)
    context=g.policy_context()
    exe=EAIExecutor(world,context,context["entities"])
    state=exe.planning.initial
    states=[state.facts.positive]
    actions=goal._events(tokens,g.aliases)
    cutting=[]
    for event in actions:
        if event.name=="slice":
            cutting.append(_resting(state,event.args[0]))
        state,_,_=exe.advance(state,event.name,event.args)
        states.append(state.facts.positive)
    passed=goal.observed_goal_outcomes(g,states,actions,world)
    return dict(failed_clauses=[i+1 for i,value in enumerate(passed) if not value],
                clauses=len(passed),unresolved=list(g.unresolved),cutting_support=cutting)

result={}
for row in rows:
    k=row["task_id"]
    if k not in before:continue
    old=before[k]
    tokens=row["target_action_tokens"][:row["reference_steps"]-1]
    result[k]=dict(original=evaluate(k,old["tl_goal"],old["tokens"],False),
                   repaired=evaluate(k,row["tl_goal"],tokens,True),
                   original_goal_on_repair=evaluate(k,old["tl_goal"],tokens,True),
                   original_plan_on_repair=evaluate(k,row["tl_goal"],old["tokens"],True),
                   goal_changed=old["tl_goal"]!=row["tl_goal"],plan_changed=tokens!=old["tokens"],
                   new_goal=row["tl_goal"],new_plan=tokens)
    print(row["task_name"],result[k]["original"]["failed_clauses"],result[k]["repaired"])
(root/"clauses.json").write_text(json.dumps(result,indent=2))
assert len(result)==13 and all(not x["repaired"]["failed_clauses"] for x in result.values())
