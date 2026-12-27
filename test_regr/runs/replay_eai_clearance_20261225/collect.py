import re,json,subprocess
from pathlib import Path
root=Path(__file__).parent
stage=(root/"assetstage.txt").read_text().strip()
assert re.fullmatch("mechanics_[0-9_]+",stage)
cmd="cd experiments/eai_igibson_replay/"+stage+" && python3 -"
rows=subprocess.check_output(["ssh","-o","BatchMode=yes","gpu2",cmd],input=(root/"inventory.py").read_bytes())
jobs=json.loads((root/"assets.json").read_text())
assert len(jobs)==92
done=[x["key"] for x in map(json.loads,rows.splitlines()) if x.get("done")]
assert sorted(done)==sorted(j["key"] for j in jobs),len(done)
(root/"inventory.jsonl").write_bytes(rows)
