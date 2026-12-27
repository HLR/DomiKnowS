"""Run in the remote asset stage. Preserve actual metadata keys and material alternatives."""
import json
from pathlib import Path
for file in sorted(Path('.').glob('[0-9]*.jsonl')):
    for line in file.read_text().splitlines():
        obj=json.loads(line)
        if obj.get('model'):
            misc=Path(obj['model'])/'misc'
            groups={}
            for name in obj['files']:
                if name.endswith('material_groups.json'):
                    groups[name]=json.loads((misc/name).read_text())[0]
            obj['material_groups']=groups
        print(json.dumps(obj))
