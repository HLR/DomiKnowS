from runpy import run_module
for name in ('execution_cases','history_cases','eai_semantic','decisions','semantic','differential','inventory'):
    print(name, flush=True)
    run_module('test_regr.runs.replay_execution.'+name, run_name='__main__')
