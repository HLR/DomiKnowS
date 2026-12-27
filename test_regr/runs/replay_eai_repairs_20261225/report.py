import json
from pathlib import Path
root = Path(__file__).parent
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
summary = read(root/"comparison.json")
details = read(root/"by-case.json")["safe-standalone"]
assert details == read(root/"by-case.json")["safe-joint"]
edits = read(root.parent/"test_regr/EmbodiedAgentInterface/scenes/reference_repairs.json")
cases = read(root/"cases.json")
results = read(root/"clauses.json")
lines = ["# EAI reference replay", "",
"Each run used all 100 BEHAVIOR and 338 VirtualHome tasks. The previous results come from the EAI rows in [the previous replay](../replay_document_bindings_20261225/). The new runs use [behavior-repaired-v1](../test_regr/EmbodiedAgentInterface/scenes/reference_repairs.md). Only files prefixed with `final-` are the completed corrected runs.", "",
"| Run | Previous admitted | Corrected admitted | Changed records | Unexpected changes | Differences from standalone |",
"|---|---:|---:|---:|---:|---:|"]
for name,r in summary.items():
    lines.append(f"| [{name}](final-{name}.jsonl) | {r['before']['admitted']} | {r['after']['admitted']} | {r['changed']} | {len(r['unexpected'])} | {len(r['mode_delta'])} |")
lines.extend(["", "The safety profile admits pending cases. In both modes, safety passes stayed at 70, pending rose from 292 to 305 and 63 had no applicable checks. All 13 changed references are pending. Policy hashes were unchanged. This measures corrected input replay, with no training or physical execution of the repaired plans.", "",
"## Changed references", "", "Clause numbers refer to the original goal, starting at 1. See [the clause checks](clauses.json), [the two upstream targets](source_goals.json), [native reset readings](resets.log) and [full safety evidence](by-case.json).", "",
"| Task | Previous failure | Correction |","|---|---|---|"])
for k,row in details.items():
    assert row["after"]["safety_status"]=="pending"
    failed=results[k]["original"]["failed_clauses"]
    why="Goal "+", ".join(map(str,failed)) if failed else row["before"]["rule"]
    lines.append(f"| {cases[k]['task_name'].replace('_',' ')} | {why} | {edits[k]['reason']} |")
(root/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
