import json, random, numpy as np
from behavior_eval.transition_model.eval_env import EvalEnv
import pybullet as p
from igibson import object_states
from igibson.object_states.open import get_relevant_joints
random.seed(8)
np.random.seed(8)
job=json.loads('{"key":"making_tea_0_Wainscott_0_int_0_2021-10-26_12-49-48","actions":["open bottom_cabinet_no_top_80","right_grasp teapot_0","left_grasp tea_bag_0","left_place_inside teapot_0","soak tea_bag_0","right_place_ontop stove_88","open fridge_97","right_grasp lemon_0","right_place_ontop breakfast_table_44","left_grasp carving_knife_0","slice lemon_0","close fridge_97","toggle_on stove_88"]}')
class SceneTableEnv(EvalEnv):
    def get_relevant_objects(self):
        super().get_relevant_objects()
        table=self.simulator.scene.objects_by_name["breakfast_table_44"]
        if table.name not in self.obj_name_to_obj:
            self.obj_name_to_idx[table.name]=len(self.addressable_objects)
            self.addressable_objects.append(table)
            self.obj_name_to_obj[table.name]=table
env=SceneTableEnv(demo_name=job['key'],mode='headless',device_idx=0)
try:
    table=env.simulator.scene.objects_by_name["breakfast_table_44"]
    assert table.states[object_states.OnFloor].get_value(env.obj_name_to_obj["room_floor_kitchen_0"])
    assert env.obj_name_to_obj[table.name] is table
    for i,op in enumerate(job["actions"]):
        a,t=op.split()
        ok=bool(env.apply_action(a.upper(),t))
        data=dict(step=i,action=op,executed=ok)
        if i in (8,9):
            from igibson.object_states.utils import clear_cached_states
            lemon=env.obj_name_to_obj["lemon_0"]
            clear_cached_states(lemon)
            data["on_table"]=bool(lemon.states[object_states.OnTop].get_value(table))
        print("READING",json.dumps(data),flush=True)
finally:env.simulator.disconnect()
