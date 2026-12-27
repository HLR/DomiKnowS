from runpy import run_module
for name in ('binding_cases','execution_cases','history_cases','eai_semantic','decisions','semantic','differential','inventory'):
    print(name, flush=True)
    run_module('test_regr.runs.replay_binding.'+name, run_name='__main__')
