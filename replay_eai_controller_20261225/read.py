from pathlib import Path
import subprocess,json,re,sys,hashlib,collections
root=Path(__file__).parent
before=root.parent/"replay_eai_native_20261225"
def rows(stage):
    name=(root/(stage+"stage.txt")).read_text()
    assert re.fullmatch("mechanics_[0-9_]+",name)
    raw=subprocess.check_output(["ssh","-o","BatchMode=yes","gpu2","cat experiments/eai_igibson_replay/"+name+"/*.jsonl"])
    dest=root/((stage or "mechanics")+".jsonl")
    dest.write_bytes(raw)
    result=collections.defaultdict(list)
    for r in map(json.loads,raw.splitlines()):result[r["key"]].append(r)
    print(stage,len(result),sum(bool(v[-1].get("done")) for v in result.values()))
    return result
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
m=rows("mouth")
for k,rs in m.items():
    print(k[:18],[(r["receiver"],bool(r.get("witness"))) for r in rs if "receiver" in r])
