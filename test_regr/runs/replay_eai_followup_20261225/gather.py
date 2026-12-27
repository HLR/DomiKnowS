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
if "mechanics" in sys.argv:
    data=rows("")
    for field in ["motor","settle"]:
        print(field,collections.Counter(r[field]["status"] for v in data.values() for r in v if field in r))
    print("errors",collections.Counter(str(r.get("error"))[:110] for v in data.values() for r in v if "error"in r).most_common(3))
    print("successful",sum(all(x.get("executed",True) for x in v) and v[-1].get("goal",False) for v in data.values()))
    assert len(data)==98 and all(v[-1].get("done") for v in data.values())
else:
    data=rows("ray")
    assert len(data)==12 and all(v[-1].get("done") for v in data.values())
    extra=rows("pose")
    assert len(extra)==3 and all(v[-1].get("done") for v in extra.values())
    for k,v in extra.items():
        assert set(data[k][0]["instances"])==set(v[0]["instances"])
        data[k].extend(v[1:-1])
    original=json.loads((before/"native.json").read_text())
    for k,v in data.items():
        entry=original[k]
        records=entry["records"]
        assert set(records[0]["instances"])==set(v[0]["instances"])
        assert entry["digest"]==digest(records)
        for r in v:
            if "part" in r:
                records.insert(-1,dict(r,sensor="multiplexer"))
            if r.get("confirmed") is True:
                print("witness",k,r["probe"],r["receiver"])
                records.insert(-1,dict(r,sensor="native_inside_trial",inside=[r["probe"],r["receiver"]]))
        entry["digest"]=digest(records)
    (root/"native.json").write_text(json.dumps(original,indent=1))
