"""Recheck immutable episode joins, finite tables, and final pytest logs."""
import json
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
tables = read("shared_cases")
assert len(tables) == 16 and sum(t["rows"] for t in tables.values()) == 272
assert sum(t["changed"] for t in tables.values()) == 64 and min(t["changed"] for t in tables.values()) > 0
print("Additional truth tables", len(tables), "rows 272, ablation switches 64")
from xml.etree import ElementTree
testcases = ElementTree.parse(here / "integration.xml").findall(".//testcase")
assert len(testcases) == 97 and all(not len(t) for t in testcases)
ablations = [t.get("name") for t in testcases if t.get("name").startswith("test_disable_restore")]
numbers = {int(name.split("[")[1].split("-")[0]) for name in ablations}
assert numbers == {29, 30, 31, 38, 43, 46, 51, 55, 56, 58, 69, 71, 74, 75, 76, 77, 80, 83, 85}
assert len(ablations) == 25
assert sum(t.get("name").startswith("test_missing_projection_cannot_certify_absence") for t in testcases) == 9
regression = ElementTree.parse(here / "regression.xml").findall(".//testcase")
assert len(regression) == 543
assert all(t.find("failure") is None and t.find("error") is None for t in regression)
skipped = [t.get("name") for t in regression if t.find("skipped") is not None]
assert len(skipped) == 1 and "optional_simulator" in skipped[0], skipped
print("Shared cases 11370, EAI effect cases 3350, VLABench semantic cases 13752")
print("Existing downstream ablations", len(composed), "new ablations", len(ablations), "additional projection removals", 9, "mappings", len(numbers))
print("Regression 542 passed, 1 skipped.", skipped, "New integration suite", len(testcases), "passed")
(here / "verification.json").write_text(json.dumps({
    "references": {domain: read(domain) for domain in ("eai", "vlabench")},
    "partial_eai": sum(x["success"] for x in sensitivity.values()),
    "shared_cases": 11370, "eai_effects": 3350, "visual_semantics": 13752,
    "additional_truth_tables": tables, "existing_ablation_checks": len(composed), "new_ablation_checks": ablations,
    "projection_removal_checks": 9,
    "integration_passed": len(testcases), "regression_passed": len(regression)-len(skipped),
    "skipped": skipped
}, indent=2))
