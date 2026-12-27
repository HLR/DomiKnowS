import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states as st
from igibson.object_states.utils import clear_cached_states
random.seed(8)
np.random.seed(8)
def log(**kw):
    print("READING",json.dumps(kw),flush=True)
job={"key":"cleaning_sneakers_0_Pomaria_1_int_0_2021-10-26_13-36-08","missing":["fixture_sweep_clear","material_compatible","pair_fit","receiver_can_contain","supports_articulation","target_supports_action"],"actions":[["open","top_cabinet_24"],["right_grasp","scrub_brush_84"],["left_grasp","soap_82"],["right_place_inside","sink_37"],["left_place_inside","sink_37"],["toggle_on","sink_37"],["soak","scrub_brush_84"],["toggle_off","sink_37"],["right_grasp","scrub_brush_84"],["left_grasp","gym_shoe_78"],["clean","gym_shoe_78"],["left_place_ontop","room_floor_living_room_0"],["left_grasp","gym_shoe_80"],["clean","gym_shoe_80"],["left_place_ontop","room_floor_living_room_0"],["left_grasp","gym_shoe_79"],["clean","gym_shoe_79"],["left_place_ontop","room_floor_living_room_0"],["left_grasp","gym_shoe_81"],["clean","gym_shoe_81"],["left_place_ontop","room_floor_living_room_0"],["left_grasp","gym_shoe_78"],["left_place_under","coffee_table_4"],["left_grasp","gym_shoe_79"],["left_place_under","coffee_table_4"],["left_grasp","gym_shoe_80"],["left_place_nextto","coffee_table_4"],["left_grasp","gym_shoe_81"],["left_place_nextto","coffee_table_4"],["right_place_nextto","hand_towel_83"]]}
env=EvalEnv(demo_name=job["key"],mode="headless",device_idx=0)
try:
    objs=env.obj_name_to_obj
    for a,t in job["actions"]:
        if not env.apply_action(a.upper(),t):log(failed=a,t=t)
    def readings():
        log(success=bool(env.task.check_success()[0]))
        for name,obj in objs.items():
            if name.startswith("gym_shoe_"):
                clear_cached_states(obj)
                log(name=name, floor=bool(obj.states[st.OnFloor].get_value(objs["room_floor_living_room_0"])),under=bool(obj.states[st.Under].get_value(objs["coffee_table_4"])),near=bool(obj.states[st.NextTo].get_value(objs["coffee_table_4"])),dusty=bool(obj.states[st.Dusty].get_value()),stained=bool(obj.states[st.Stained].get_value()))
        for a,state,b in [("soap_82",st.Inside,"sink_37"),("hand_towel_83",st.OnTop,"countertop_31"),("scrub_brush_84",st.NextTo,"hand_towel_83")]:
            log(a=a,b=b,rel=bool(objs[a].states[state].get_value(objs[b])))
    readings()
    env.final_step()
    readings()
finally:env.simulator.disconnect()
