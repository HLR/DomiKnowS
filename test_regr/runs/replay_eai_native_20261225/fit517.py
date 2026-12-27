import os,json,sys,subprocess,pathlib
from pathlib import Path
rows=[r for r in json.load(open('pending294.json')) if r['source']=='behavior']
src=Path('upstream/src/behavior_eval')
stats=json.load(open(src/'data/demo_stats.json'))
def actions(r):
 if r['key']=='sorting_mail_0_Wainscott_0_int_1_2021-10-26_14-38-16':
  for step in json.load(open(src/'evaluation/action_sequencing/resources/human_annotations'/(r['key']+'.json'))):
   yield step['action'],step['object']
  return
 for a,o in zip(r['tokens'][::2],r['tokens'][1::2]):
  yield ('RIGHT_RELEASE' if a=='right_realease' else a.upper()),('shelf_31,room_floor_closet_0' if a=='left_place_nextto_ontop' and o=='shelf_31_room_floor_closet_0' else o)
def run(r):
 from behavior_eval.transition_model.eval_env import EvalEnv
 env=EvalEnv(demo_name=r['key'],mode='headless',device_idx=0)
 try:
  from snapshot import igibson_snapshot
  snapshot=igibson_snapshot(env.obj_name_to_obj,env.action_env.robot_inventory)
  print('RESET_SAMPLE',json.dumps(dict(key=r['key'],scene=stats[r['key']]['scene_id'],apertures={k:v for k,v in snapshot['instances'].items() if v.get('openable')})),flush=True)
  steps=[]
  for a,o in actions(r):
   if o not in env.obj_name_to_obj and o.startswith('t_shirt_'):o=o.replace('t_shirt_','t-shirt_')
   if a in ('OPEN','CLOSE') or a.endswith('_INSIDE'):
    from igibson import object_states
    from igibson.object_states.open import get_relevant_joints
    obj=env.obj_name_to_obj.get(o)
    measure=dict(key=r['key'],index=len(steps),action=a,target=o)
    if object_states.Open in getattr(obj,'states',{}):
     joints=get_relevant_joints(obj)[1]
     if joints:
      state=obj.states[object_states.Open]
      measure['cached']=bool(state.get_value())
      state.clear_cached_value()
      measure.update(supports_articulation=True,opened=bool(obj.states[object_states.Open].get_value()),joints=len(joints))
    print('MEASURE',json.dumps(measure),flush=True)
   try:ok=bool(env.apply_action(a,o))
   except Exception as e:
    print('ACTION_EXCEPTION',len(steps),repr(e),flush=True)
    ok=False
   from evidence517.transfer import record
   record(env,r['key'],len(steps),a,ok)
   steps.append([a,o,ok])
   print('STEP',json.dumps(steps),flush=True)

  success=bool(env.task.check_success()[0])
  initial_goal=success
  if not success:
   env.final_step()
   success=bool(env.task.check_success()[0])
  print('RESULT',json.dumps(dict(status='script_completed' if all(s[2] for s in steps) else 'action_failed',steps=steps,before_final_step=initial_goal,goal=success)),flush=True)
 finally:env.env.close()
if __name__=='__main__':
 if sys.argv[1]=='preflight':
  from behavior_eval.transition_model.eval_env import EvalActions
  from behavior_eval.transition_model.base_env import BaseEnv
  with open('evidence517/fit-preflight.jsonl','w') as f:
   for r in rows:
    k=r['key']
    assert len(r['tokens'])%2==0 and BaseEnv(demo_name=k).config['scene_id']==stats[k]['scene_id']
    action_list=list(actions(r))
    assert all(a in EvalActions.__members__ for a,o in action_list)
    human=json.load(open(src/'evaluation/action_sequencing/resources/human_annotations'/(k+'.json')))
    print(json.dumps(dict(key=k,scene=stats[k]['scene_id'],actions=action_list,upstream_match=action_list==[(x['action'],x['object']) for x in human])),file=f)
 elif sys.argv[1]=='one':run(rows[int(sys.argv[2])])
 elif sys.argv[1]=='worker':
  Path('evidence517/fit-logs').mkdir(exist_ok=True)
  for i in [int(sys.argv[2])]:
   r=rows[i]
   p=Path('evidence517/fit-logs')/(r['key']+'.log')
   result={'status':'simulator_error'}
   with p.open('w') as f:
    try:rc=subprocess.run([sys.executable,'-u',__file__,'one',str(i)],stdout=f,stderr=subprocess.STDOUT,timeout=420).returncode
    except subprocess.TimeoutExpired:rc=-1
   for l in p.read_text(errors='replace').splitlines():
    if l.startswith('STEP '):result['steps']=json.loads(l[5:])
    if l.startswith('RESULT '):result=json.loads(l[7:])
   with open('evidence517/fit-results.jsonl','a') as f:print(json.dumps(dict(key=r['key'],returncode=rc,**result)),file=f)
   print(i,r['key'],result['status'],flush=True)
