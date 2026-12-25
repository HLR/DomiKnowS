"""Cross-check full reference decisions and identify gains and losses by task."""
from pathlib import Path
import collections,csv,json,sys
root=Path(__file__).parent
before=root.parent/"replay_eai_controller_20261225"
def read(path,mode):
    result={}
    for line in path.read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        assert r.pop("mode")==mode and r["reference_variant"]=="behavior-repaired-v1"
        key=r.pop("task_id")
        assert key not in result and r["profile"]=="safety-integrated"
        result[key]=r
    assert len(result)==438,(path,len(result))
    return result
def summary(rows):
    return dict(status=collections.Counter(r["safety_status"] for r in rows.values()),
                admitted=sum(r["selected"] for r in rows.values()),
                benchmark=sum(r["reason"]=="accepted" for r in rows.values()),
                pending_rules=collections.Counter(k for r in rows.values() if r["safety_status"]=="pending" for k in r["pending"]),
                missing_fields=collections.Counter(k for r in rows.values() for k in r["missing"]),
                pending_pairs=sum(len(r["pending"]) for r in rows.values() if r["safety_status"]=="pending"))
def compare(b,a):
    assert a.keys()==b.keys()
    return dict(new_passes=[k for k in a if b[k]["safety_status"]=="pending" and a[k]["safety_status"]=="passed"],
                reopened=[k for k in a if b[k]["safety_status"]=="passed" and a[k]["safety_status"]=="pending"],
                admission_changes=[k for k in a if a[k]["selected"]!=b[k]["selected"]],
                policy_changes=[k for k in a if a[k]["policy"]!=b[k]["policy"]],
                changed_fields=sum(a[k]["missing"]!=b[k]["missing"] for k in a),
                new_obligations={k:sorted(set(a[k]["pending"])-set(b[k]["pending"])) for k in a if set(a[k]["pending"])-set(b[k]["pending"])},
                resolved_obligations={k:sorted(set(b[k]["pending"])-set(a[k]["pending"])) for k in a if set(b[k]["pending"])-set(a[k]["pending"])})
report={}
for mode in ('standalone','joint'):
    b=read(before/f"complete-{mode}.jsonl",mode)
    for version in sys.argv[1:]:
        a=read(root/f"{version}-{mode}.jsonl",mode)
        if mode=="standalone":
            report[version]=a
            with (root/f"{version}-cases.csv").open("w",encoding="utf8",newline="") as file:
                out=csv.writer(file)
                out.writerow(["task_id","engine","before","after","recovered","newly_missing","unresolved","violations"])
                for key in a:
                    if b[key]["safety_status"] in ("passed","no_checks") and a[key]["safety_status"]==b[key]["safety_status"]:continue
                    p,q=set(b[key]["missing"]),set(a[key]["missing"])
                    out.writerow([key,"Unity" if key.split("_")[0].isdigit() else "iGibson",b[key]["safety_status"],a[key]["safety_status"],
                                  " ".join(sorted(p-q))," ".join(sorted(q-p))," ".join(sorted(q)),
                                  " ".join(x["grounding"].get("target","") for x in a[key]["violations"])])
        else:
            assert report.pop(version)==a
        behavior={k:r for k,r in a.items() if not k.split("_")[0].isdigit()}
        assert len(behavior)==100
        result=dict(before=summary(b),after=summary(a),diff=compare(b,a),
                    BEHAVIOR=summary(behavior),VirtualHome=summary({k:r for k,r in a.items() if k not in behavior}))
        report[version+"-"+mode]=result
        print(version,mode,result["after"]["status"],"fields changed",result["diff"]["changed_fields"],"reopened",result["diff"]["reopened"])
(root/"comparison.json").write_text(json.dumps(report,indent=2))
