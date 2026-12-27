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
assert cases["counts"]["cases"]==3350 and not cases["changes"]
assert sum(read("history_cases").values())==701 and set(map(int, read("history_cases")))==set(range(40,50))
assert read("semantic")["total"]==11125 and not read("semantic")["differences"]
extra=read("differential")["summary"]
assert sum(x["cases"] for x in extra.values())==2627 and not any(x["changes"] for x in extra.values())
assert sum(read("decisions").values())==2076 and set(map(int,read("decisions")))==set(range(28,40))
tests={}
for log in ("core","more","history","ablation"):
    content=(here/(log+".log")).read_text()
    assert " failed" not in content.splitlines()[-1] and " passed" in content.splitlines()[-1], log
    tests.update(dict(re.findall(r"^(test_regr.+?::.+?) (PASSED|FAILED|SKIPPED) ",content,re.M)))
print(Counter(tests.values()))
assert Counter(tests.values())=={"PASSED":451,"SKIPPED":1}
(here/"tests.json").write_text(json.dumps(tests,indent=2))
