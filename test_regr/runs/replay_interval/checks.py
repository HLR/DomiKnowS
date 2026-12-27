from runpy import run_module
for name in ('interval_cases','composed','binding_cases','execution_cases','history_cases','eai_semantic','decisions','semantic','differential','inventory'):
    print(name, flush=True)
    run_module('test_regr.runs.replay_interval.'+name, run_name='__main__')
