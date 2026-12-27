from pathlib import Path
import json
from components import check
d=Path(__file__).parent
records=[json.loads(line) for line in (d/"components.jsonl").read_text().splitlines()]
source={r['uid']:r for r in map(json.loads,(d/"expanded.jsonl").read_text().splitlines())}
for i,r in enumerate(records):
    if "error" in r:
        records[i]=check(source[r["uid"]])
        print(records[i])
(d/"verified.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
