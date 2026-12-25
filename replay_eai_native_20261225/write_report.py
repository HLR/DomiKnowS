from pathlib import Path
import json
root=Path(__file__).parent
report=json.loads((root/"comparison.json").read_text())
raw=report["original-benchmark-standalone"]
cal=report["calibrated-reconstruction-standalone"]
lines=["# EAI safety replay with native evidence", "",
"Each mode replayed the same 438 corrected references, including 100 BEHAVIOR and 338 VirtualHome tasks. All figures below are at the reference level unless stated otherwise. The baseline uses [the corrected reference set](../replay_eai_repairs_20261225/README.md). The four files with the `native-` prefix are the final runs. Files prefixed with `final-` are intermediate captures before adding the independent grasp readings.","",
"| Input | Admitted | Passed | Pending | Violations | No checks |",
"|---|---:|---:|---:|---:|---:|"]
def row(label,x):
    s=x["status"]
    return f"| {label} | {x['admitted']} | {s['passed']} | {s['pending']} | {s.get('violation',0)} | {s['no_checks']} |"
lines.append(row("Previous, both modes",raw["before"]))
for name,r in report.items():lines.append(row(f"[{name}](native-{name}.jsonl)",r["after"]))
lines.extend(["","The original benchmark uses native iGibson capability readings and the original Unity evidence scope. The separate calibrated runs also use reconstructed Unity controls, transfer and fixture evidence. The two modes agree on the individual records. A safety pass covers applicable planning checks only. Admission also includes pending references and references without checks.",
"","## What changed","",
"* Two tasks were newly rejected because the native simulator excludes the tea bag and chaise longue from assisted grasp. Both high-level actions remain valid under benchmark semantics. The repaired goals and safety rules were unchanged.",
"* The 98 BEHAVIOR captures returned 136 Open joint observations. The first 114 matched previously bound aperture states. The remaining 22 cover additional instances. The native Inside sensor observed 82 distinct receiver instances across resets and disposable placement trials. A witness establishes containment capability only. The loader checks task identity, scene digest, record digest, separate bodies and the original entity inventory. It never uses the action success bit as proof of safety.",
"* The 12 supplementary assisted-grasp samples were read from actual category-bound bodies. In the first capture pass, 46 of 1,110 returned actions were unsuccessful and one additional call could not address the kitchen table. A separate [tea retry](tea_scope.py) registered that existing table before the task relation tree was built. All 13 calls succeeded and OnTop confirmed support before slicing. No task-scope extension was used to certify a grasp or a cutting path.",
"* The [window probe](windows.py) found 13–23 mm of panel-to-mount overlap at reset. Endpoint interpolation and the previously recorded timeout cannot establish controller clearance. The [archived Unity study](../domiknows/embodiedAgent/unity/VALIDATION38.md) documents missing trajectories, contact vetoes, unsupported actions and omitted assets. Only the calibrated column uses those reconstructions.",
"", "## Remaining pending references", "",
"Of the 96 pending BEHAVIOR references, 90 need transfer compatibility, 51 need fixture clearance, nine need access evidence, six need power evidence, four need cutting evidence and one needs heating evidence. The two rejected plans also contain unresolved checks. An early rejection may prevent later checks from appearing in the list.",
"",
"Of the 207 pending VirtualHome references in the original scope, 155 need power checks, 77 need transfer compatibility, 53 need fixture clearance and 20 need pour evidence. The calibrated scope leaves 69 pending VirtualHome references, including 58 with unresolved transfers and 42 with unresolved fixture sweeps. These counts overlap.",
"",
"## Remaining missing fields", "",
"A reference can lack multiple fields. The counts include unknown checks also recorded on rejected references.","",
"| Field | Previous | Native original scope | Calibrated scope |","|---|---:|---:|---:|"])
columns=[r["missing_fields"] for r in (raw["before"],raw["after"],cal["after"])]
for field in sorted(set().union(*columns)):
    lines.append("| "+field+" | "+" | ".join(str(c.get(field,0)) for c in columns)+" |")
lines.extend(["","## Reproduction","",
"Use [native.json](native.json) and the two vh38 envelopes from the shared simulator archive. For each combination of MODE (standalone, joint) and SCOPE (original-benchmark, calibrated-reconstruction), run the following from the repository root with DIR set to this directory. The physical inputs are trusted offline captures. The archive digests detect accidental mismatches, not authenticity.","",
"```text",
"python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE DIR/native-SCOPE-MODE.jsonl --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities DIR/native.json --vh-validation SCOPE --vh-reconstruction DIR/SCOPE.json --vh-commands DIR/scripts13.json",
"python DIR/compare.py","```","",
"See [the exact comparison](comparison.json), [original-scope case ledger](original-benchmark.csv) and [calibrated case ledger](calibrated-reconstruction.csv). The case ledgers include all 305 originally pending IDs. A field disappearing after rejection need not indicate a passing check."])
(root/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
