"""Recheck immutable episode joins, finite tables, and final pytest logs."""
from collections import Counter
import json
import re
from .compare import here,compare

def read(name):
    return json.loads((here / (name+".json")).read_text())

for domain,total,passed,transitions in (("eai",438,427,4689),("vlabench",4500,4500,10770)):
    compare(domain)
    summary=read(domain)
    assert not summary["disagreements"]
    for mode in ("standalone","joint"):
        row=summary[mode]
        assert row["episodes"]==total and row["outcomes"]["accepted"]==passed
        assert row["transitions"]==transitions and not row["changes"]
cases=read("eai_semantic")
assert cases["counts"]["cases"]==3350 and len(cases["changes"])==46
for item in cases["changes"]:
    for version,expected in (("before",True),("after",False)):
        assert any(len(f)==3 and f[1:]==["cup","cup"] for f in item[version][0]) == expected
    assert item["after"][1]==dict(zip(("left","right"),item["held"]))
assert read("semantic")["total"]==11125 and not read("semantic")["differences"]
extra=read("differential")["summary"]
assert sum(x["cases"] for x in extra.values())==2627 and not any(x["changes"] for x in extra.values())
assert sum(read("decisions").values())==2076 and set(map(int,read("decisions")))==set(range(28,40))
tests={}
for log in ("suite2","extra","ablation2"):
    content=(here/(log+".log")).read_text()
    tests.update(dict(re.findall(r"^(test_regr.+?::.+?) (PASSED|FAILED|SKIPPED) ",content,re.M)))
print(Counter(tests.values()))
assert Counter(tests.values())=={"PASSED":422,"SKIPPED":1}
(here/"tests.json").write_text(json.dumps(tests,indent=2))
