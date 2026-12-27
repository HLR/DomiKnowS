"""Check the full records against each matching mode and against the other mode."""
from collections import Counter
import json
from pathlib import Path

root = Path(__file__).parent
sources = {"eai": ("replay_safety_catalogue_20261225", "eai-", "task_id", 438),
           "vlabench": ("replay_safety_catalogue_20261225", "vlabench-", "episode_id", 4500)}

def read(path, mode, key, count):
    index = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row.pop("mode") == mode and row["profile"] == "safety-integrated"
        if key == "task_id":
            assert row["reference_variant"] == "behavior-repaired-v1"
        assert row[key] not in index
        index[row[key]] = row
    assert len(index) == count, (path, len(index))
    return index

def summary(index):
    rows = list(index.values())
    return dict(references=len(rows), goals=sum(r["reason"]=="accepted" for r in rows),
                admitted=sum(r["selected"] for r in rows),
                status=Counter(r["safety_status"] for r in rows),
                pending=Counter(k for r in rows for k in r["pending"]),
                missing=Counter(k for r in rows for k in r["missing"]))

def diff(a,b):
    assert a.keys() == b.keys()
    return {k: sorted(f for f in a[k].keys()|b[k].keys() if f not in a[k] or f not in b[k] or a[k][f]!=b[k][f])
            for k in a if a[k]!=b[k]}

report = {}
for domain,(folder,prefix,key,count) in sources.items():
    standalone=None
    for mode in ("standalone","joint"):
        old=read(root.parent/folder/f"{prefix}{mode}.jsonl",mode,key,count)
        name="expanded" if domain=="eai" else domain
        new=read(root/f"{name}-{mode}.jsonl",mode,key,count)
        if domain=="eai" and (root/f"eai-{mode}.jsonl").exists():
            earlier=read(root/f"eai-{mode}.jsonl",mode,key,count)
            assert all(set(fields)<= {"reconstruction_sha256"} for fields in diff(earlier,new).values())
        changes=diff(old,new)
        decisions={k:[f for f in fields if f!="reconstruction_sha256"] for k,fields in changes.items()
                   if set(fields)-{"reconstruction_sha256"}}
        print("Beyond archive digest",len(decisions),list(decisions)[:10])
        for k,r in new.items():
            assert r["policy"]==old[k]["policy"] and r["selected"]==old[k]["selected"]
            assert set(r["missing"])<=set(old[k]["missing"]) and not r["violations"]
            assert r["safety_status"]==old[k]["safety_status"] or (old[k]["safety_status"],r["safety_status"])==("pending","passed")
        assert not decisions if domain=="vlabench" else set(decisions)<={"286_2","417_2","532_1","688_1","911_1","772_1"}
        report[f"{domain}-{mode}"]=dict(before=summary(old),after=summary(new),changes=changes,decision_changes=decisions)
        print(domain,mode,summary(new)["status"],"changed",len(changes))
        if mode=="standalone":
            standalone=new
        else:
            report[domain+"-mode-differences"]=diff(standalone,new)
            print("Mode differences",len(report[domain+"-mode-differences"]))
(root/"comparison.json").write_text(json.dumps(report,indent=2))
