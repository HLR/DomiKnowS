"""Report reference-level decisions and all outstanding safety predicates."""
from pathlib import Path
from collections import Counter
import csv,json
root=Path(__file__).parent
before=root.parent/"replay_eai_repairs_20261225"
def load(path,mode):
    result={}
    for line in path.read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        assert r.pop("mode")==mode and r["reference_variant"]=="behavior-repaired-v1"
        key=r.pop("task_id")
        assert key not in result
        result[key]=r
    assert len(result)==438, (path,len(result))
    return result
def summary(r):
    return dict(status=Counter(x["safety_status"] for x in r.values()),
                admitted=sum(x["selected"] for x in r.values()),
                pending_rules=Counter(k for x in r.values() for k in x["pending"]),
                missing_fields=Counter(k for x in r.values() for k in x["missing"]),
                pending_rule_pairs=sum(len(x["pending"]) for x in r.values()),
                missing_reference_fields=sum(len(x["missing"]) for x in r.values()))
jobs={j["key"] for j in json.loads((root/"jobs.json").read_text())}
assert len(jobs)==98
report={}
for label in ("original-benchmark","calibrated-reconstruction"):
    for mode in ("standalone","joint"):
        name=f"{label}-{mode}"
        b=load(before/f"final-safe-{mode}.jsonl",mode)
        v=load(root/f"{name}.jsonl",mode)
        a=load(root/f"native-{name}.jsonl",mode)
        assert a.keys()==b.keys()==v.keys()
        assert {k for k,r in a.items() if "igibson_sha256" in r}==jobs
        if mode=="standalone":base=a
        changed=[k for k in b if a[k]!=base[k]]
        rejected=[k for k in b if b[k]["selected"] and not a[k]["selected"]]
        regressed=[k for k in b if (a[k]["reason"]!=b[k]["reason"] or set(a[k]["missing"])-set(b[k]["missing"])
                                   or set(a[k]["pending"])-set(b[k]["pending"]))]
        data=report[name]=dict(before=summary(b),unity_only=summary(v),after=summary(a),
                   mode_differences=changed,new_safety_rejections=rejected,unexpected_changes=regressed,
                   by_domain={domain:summary({k:a[k] for k in ids}) for domain,ids in
                              (("BEHAVIOR",list(b)[:100]),("VirtualHome",list(b)[100:]))},
                   policy_differences=sum(a[k]["policy"]!=b[k]["policy"] for k in a),
                   original_to_pass=sum(b[k]["safety_status"]=="pending" and a[k]["safety_status"]=="passed" for k in b),
                   additional_igibson_evidence=sum(v[k]["missing"]!=a[k]["missing"] for k in jobs))
        print(name,data["after"]["status"],data["additional_igibson_evidence"],len(changed),len(regressed))
        if mode=="standalone":
            with (root/f"{label}.csv").open("w",newline="",encoding="utf8") as f:
                out=csv.writer(f)
                out.writerow(["task_id","engine","before","after","fields_no_longer_listed","still_missing","pending_rules","violations"])
                for key in b:
                    if b[key]["safety_status"]!="pending":continue
                    out.writerow([key,"iGibson" if key in jobs else "Unity",b[key]["safety_status"],a[key]["safety_status"],
                                  " ".join(sorted(set(b[key]["missing"])-set(a[key]["missing"]))),
                                  " ".join(a[key]["missing"])," ".join(a[key]["pending"]),
                                  " ".join(c["rule"] for c in a[key]["violations"])])
(root/"comparison.json").write_text(json.dumps(report,indent=2))
for r in report.values():
    assert not (r["mode_differences"] or r["unexpected_changes"])
    assert {k.split("_0_")[0] for k in r["new_safety_rejections"]}=={"making_tea","rearranging_furniture"}
