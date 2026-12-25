from pathlib import Path
import collections,json,csv,sys
root=Path(__file__).parent
before=root.parent/"replay_eai_actuation_20261225"
def runs(path):
    results={r["key"]:r["status"] for r in map(json.loads,(before/"results.jsonl").open())}
    trials={(r["plan"],r["index"],r["rule"]):r for r in map(json.loads,(path/"trial-results.jsonl").open())}
    assert len(results)==207
    return results,trials
keys={r["task_id"] for r in map(json.loads,(before/"current-standalone.jsonl").open()) if "igibson_sha256" not in r and r["safety_status"]=="pending"}
assert len(keys)==59
old,a=runs(before)
new,b=runs(root)
assert new.keys()==old.keys()
print("Fixed script inventory",collections.Counter(new[k] for k in keys))
print("trials",len(a),len(b))
changes=[]
for key in sorted(a.keys()|b.keys()):
    prev,next_=a.get(key,{}),b.get(key,{})
    if prev.get("passed")!=next_.get("passed"):
        changes.append(dict(plan=key[0],index=key[1],rule=key[2],before=prev.get("passed"),after=next_.get("passed"),command=next_.get("command",prev.get("command")),reason=next_.get("reason")))
for item in changes:print(item["plan"],item["index"],item["command"],item["before"],item["after"])
(root/"changes.json").write_text(json.dumps(changes,indent=2))
