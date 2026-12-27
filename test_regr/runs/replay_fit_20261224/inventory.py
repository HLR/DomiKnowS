from pathlib import Path
import json
d=Path(__file__).parent
base=d.parent/'replay_safety_bindings_20261224_133500'
root=d.parent/'test_regr/VLABenchAgentInterface/data/planning'
with (d/'inventory.jsonl').open('w',encoding='utf8') as out:
    for l in (base/'after-standalone-vlabench.jsonl').read_text().splitlines():
        r=json.loads(l)
        if 'pair_fit' not in r['missing']:continue
        p=root/r['episode_id']
        conf=json.loads(next((p/'env_config').rglob('*.json')).read_text(encoding='utf8'))
        seq=json.loads(next((p/'output').glob('*.json')).read_text(encoding='utf8'))
        print(json.dumps([r['episode_id'],conf.get('task',conf)['components'],seq.get('skill_sequence',seq.get('operation_sequence'))]),file=out)

