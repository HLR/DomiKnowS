"""Recheck immutable episode joins, finite tables, and final pytest logs."""
from collections import Counter
import json
import re
from .compare import here,compare

def read(name):
    return json.loads((here / (name+".json")).read_text())

for domain,total,passed,transitions in (("eai",438,427,4689),("vlabench",4500,4500,10770)):
    compare(domain, "_final" if domain == "eai" else "_verified")
    summary=read(domain)
    assert not summary["disagreements"]
    for mode in ("standalone","joint"):
        row=summary[mode]
        assert row["episodes"]==total and row["outcomes"]["accepted"]==passed
        assert row["transitions"]==transitions and not row["changes"]
# Separate sensitivity run with the narrower evidence profile.
sensitivity = read("partial_score")
assert len(sensitivity) == 438 and sum(x["success"] for x in sensitivity.values()) == 416
for mode in ("standalone", "joint"):
    with (here / (mode + "eai.jsonl")).open() as stream:
        accepted = {row["task_id"]: row["reason"] == "accepted" for row in map(json.loads, stream) if "task_id" in row}
    assert accepted == {key:score["success"] for key,score in sensitivity.items()}
scores = read("score")
assert len(scores) == 438 and sum(row["success"] for row in scores.values()) == 427
for mode in ("standalone", "joint"):
    with (here / (mode + "eai_final.jsonl")).open() as stream:
        accepted = {row["task_id"]: row["reason"] == "accepted" for row in map(json.loads, stream) if "task_id" in row}
    assert accepted == {key:score["success"] for key,score in scores.items()}
cases=read("eai_semantic")
assert cases["counts"]["cases"]==3350 and not cases["changes"]
assert sum(read("history_cases").values())==701 and set(map(int, read("history_cases")))==set(range(40,50))
assert read("semantic")["total"]==11125 and not read("semantic")["differences"]
extra=read("differential")["summary"]
assert sum(x["cases"] for x in extra.values())==2627 and not any(x["changes"] for x in extra.values())
assert sum(read("decisions").values())==2076 and set(map(int,read("decisions")))==set(range(28,40))
execution = read("execution_cases")
assert sum(execution["cases"].values()) == 2927
assert set(map(int, execution["cases"])) == set(range(50,62))
assert len(execution["changed"]) == 23 and min(execution["changed"].values()) > 0
assert sum(execution["changed"].values()) == 532
bindings = read("binding_cases")
assert sum(bindings["cases"].values()) == 2427
assert set(map(int, bindings["cases"])) == set(range(62,74))
assert len(bindings["changed"]) == 24 and min(bindings["changed"].values()) > 0
assert sum(bindings["changed"].values()) == 74
interval = read("interval_cases")
assert sum(interval["cases"].values()) == 3239
assert set(map(int, interval["cases"])) == set(range(74,86))
assert len(interval["changed"]) == 17 and min(interval["changed"].values()) > 0
assert sum(interval["changed"].values()) == 34
composed = read("composed")
assert set(composed) == set(interval["changed"]) | {"binding_ready"}
assert all(row["active"] == row["restored"] != row["disabled"] for row in composed.values())
tests = {}
for log in ("morevisual", "morecore", "finalrepeat", "finalbindings", "intervals", "readable"):
    content = (here / (log + ".log")).read_text(encoding="utf8").replace(chr(92), "/")
    assert " passed" in content.splitlines()[-1], log
    rows = dict(re.findall(r"^(test_regr.+?::.+?) (PASSED|FAILED|SKIPPED|ERROR) ", content, re.M))
    count = int(re.search(r"collected (\d+) items", content).group(1))
    assert len(rows) == count, (log, len(rows), count)
    assert "FAILED" not in rows.values(), log
    tests.update(rows)
print(Counter(tests.values()))
assert set(tests.values()) <= {"PASSED","SKIPPED"}
assert len(tests) >= 543
prior = json.loads((here.parent / "replay_binding" / "tests.json").read_text())
assert all(tests.get(name.replace(chr(92), "/")) == status for name, status in prior.items())
assert all("optional_simulator" in name for name, result in tests.items() if result=="SKIPPED")
(here/"tests.json").write_text(json.dumps(tests,indent=2))
