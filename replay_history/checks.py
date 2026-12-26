from runpy import run_module
for name in ('history_cases','eai_semantic','decisions','semantic','differential','inventory'):
    print(name, flush=True)
    run_module('replay_history.'+name, run_name='__main__')
