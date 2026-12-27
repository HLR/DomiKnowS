"""Verify the frozen report inputs, including reruns of initially failing tests."""
from collections import Counter
import json
import re
from .compare import here

def read(name):
    return json.loads((here / (name+".json")).read_text())

for domain in ("task_id","episode_id"):
    summary = read(domain)
    assert not summary["across_modes"]
    for mode in ("standalone","joint"):
        row = summary[mode]
        assert not row["prior"]
        if domain=="task_id":
            assert row["reasons"]=={"accepted":427,"goal":11}
            assert row["traces"]==4689
            assert row["snapshot"]=={"31_1":["trace"]}
            assert len(row["changed_steps"])==1
            assert row["changed_steps"][0][:3]==["31_1",24,["putobjback",["sponge_1002"]]]
            assert row["changed_steps"][0][3] in (here/"releasebefore.log").read_text()
            assert row["changed_steps"][0][4] in (here/"release.log").read_text()
        else:
            assert row["reasons"]=={"accepted":4500}
            assert row["traces"]==10770
            assert not row["seven"] and not row["snapshot"] and not row["changed_steps"]

cases=read("eai_semantic")
assert cases["counts"]["cases"]==3350 and len(cases["changes"])==250
for item in cases["changes"]:
    name=item["name"]
    l,r=item["held"]
    allowed=[l] if name.startswith("left") else [r] if name.startswith("right") else [l,r]
    assert not any(allowed) or (item["args"] and item["args"][0] not in allowed)
    assert item["after"][1]=={"left":l,"right":r}

assert read("semantic")["total"]==11125 and not read("semantic")["differences"]
extra=read("differential")["summary"]
assert sum(x["cases"] for x in extra.values())==2627
assert not any(x["changes"] for x in extra.values())

tests={}
for log in ("finaltests","receipttests","eaijointtests","identity"):
    s=(here/(log+".log")).read_text()
    tests.update(dict(re.findall(r"^(test_regr.+?::.+?) (PASSED|FAILED|SKIPPED) ",s,re.M)))
assert Counter(tests.values())=={"PASSED":325,"SKIPPED":1}
(here/"tests.json").write_text(json.dumps(tests,indent=2))
print("Verified both archives, cross-mode results, transition changes, semantic comparisons and test reruns.")
