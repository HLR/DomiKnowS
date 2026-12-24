from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.embodied_runtime import planner_context
from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import planning_evidence
from pathlib import Path
for task in ["CommenSence/select_billiards_common_sense","Complex/texas_holdem","Complex/cook_dishes","Complex/hammer_nail_and_hang_picture","Complex/take_chemistry_experiment"]:
 ex=load_planning_examples(Path("test_regr/VLABenchAgentInterface/data/planning")/task/"example0")[0]
 ctx=planner_context("vlabench",planner_context("vlabench",ex))
 _,ev=planning_evidence("vlabench",ctx,None)
 print(task,bool(ev.planning.placement),set(ctx["entity_table"])-ctx["safety_metadata"]["classes"].keys(),ctx["safety_metadata"]["room_name"])

