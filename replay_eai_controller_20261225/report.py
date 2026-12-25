from pathlib import Path
import json,collections
root=Path(__file__).parent
r=json.loads((root/"comparison.json").read_text())
main=r["complete-standalone"]
diff=main["diff"]
lines=["# Safety-integrated EAI replay with updated simulator observations","",
"All six runs used 438 corrected EAI references, including 100 BEHAVIOR and 338 VirtualHome tasks. All standalone and joint decisions agreed within each configuration, including each reference’s missing predicates and violations. The same [previous calibrated evaluation](../replay_eai_followup_20261225/README.md) supplies the baseline.","",
"| Input | Goal accepted | Admitted | Passed | Pending | Violations | No checks |",
"|---|---:|---:|---:|---:|---:|---:|"]
def row(label,data):
    s=data["status"]
    lines.append(f"| {label} | {data['benchmark']} | {data['admitted']} | {s['passed']} | {s['pending']} | {s['violation']} | {s['no_checks']} |")
row("Previous",main["before"])
for stage,label in [("vh39","Original Unity with new grip and upright probes"),("rerun","Fresh Unity and oriented probes"),("complete","Final with teapot probe")]:
    for mode in ["standalone","joint"]:
        run=stage+"-"+mode
        row(f"[{label}, {mode}]({run}.jsonl)",r[run]["after"])
lines+=["","The safety-integrated planner admits pending references. Moving from violation to pending does not count as a safety pass. Neither a symbolic goal nor a calibrated simulation authorizes robot execution.","",
"## What changed","",
f"Among the 161 previously pending plans, {len(diff['new_passes'])} became passes. Of the previously passing plans, {len(diff['reopened'])} reopened. The number of admission changes was {len(diff['admission_changes'])}. The policy hash changed for {len(diff['policy_changes'])} rows.",
"",
"### Tea and furniture","",
"The original iGibson assisted-grasp restriction remains in force for both objects. The new catalog supplies an alternative, planning-only physical grasp for the left hand on tea_bag_0 after opening the cabinet and picking up the teapot in the right hand. The binding requires the exact reset, action, object and prefix. It does not apply to a different ordering, the opposite hand or an assisted-only execution.",
"",
"The hand was positioned near the bag before closure in a disposable simulation. The initial 60 mm wrist motion produced 117 ticks of external contact and was excluded. The 56 mm motion produced three identical native recordings at seeds 30, 31 and 32. Each captured 600 ticks at 240 Hz. During the last half-second the bag stayed at least 43 mm above its initial height with at least two finger links in contact, no outside support and no attachment. There was no external hand contact in the trace. These repeated deterministic readings establish grasp capability only. The approach, delivery and release were not validated.",
"",
"All 21 tested near-surface right-hand poses contacted the 9.07 kg chaise. Peak displacement was 2.1 mm, with no sustained lift. The original assisted rejection remains. No alternate action was substituted for the required move. See [chaise trials](friction0.log), [initial lift](lift0.log), [shorter lift](liftB0.log) and [the selected hand controller](liftB0.py).",
"",
"### Receiver geometry","",
"Collision probes found physical openings in 18 rigid receiver instances. The loader requires no movable links, no closure joints, no attached constraints, nine parallel rays to the inner surface and 32 surrounding wall hits on the same body. The stockings required oriented rays. A native Inside witness is required in addition to this geometry. Only the requirement for a movable closure is addressed. Neither material compatibility nor fit of the selected load follows from the opening.",
"",
"### Unity rerun","",
"The isolated stage vh39verify161 retained the 142 previously resolved Unity scene records and the existing supplementary evidence. It reran all 65 previously pending VirtualHome scripts and rebuilt the calibrated profiles. Of these scripts 24 completed and 41 stopped, unchanged by ID. The complete 225-trial comparison found one changed result. In 710_2 the repeated cabinet opening at operation 3 produced three avatar-contact samples. A clear bounded prefix cannot override those samples. This plan was already pending on transfers.",
"",
"## Outstanding checks","",
"| Rule | BEHAVIOR pending | VirtualHome pending |","|---|---:|---:|"]
for name in sorted(main["after"]["pending_rules"]):
    lines.append(f"| {name} | {main['BEHAVIOR']['pending_rules'].get(name,0)} | {main['VirtualHome']['pending_rules'].get(name,0)} |")
lines+=["","Counts overlap when a plan has multiple missing checks. The rejected plan is excluded from pending totals. Transfers require independent material compatibility and geometry or verified controller evidence. The native high-level placement setter and visual textures do not supply those facts. The iGibson toggle state does not report electrical connection or dryness.","",
"See [the reference ledger](complete-cases.csv), [the comparison](comparison.json), [trial changes](changes.json), [the calibrated Unity evidence](calibrated-reconstruction.json) and [the iGibson catalog](complete.json).",
"","## Reproduction","","Use MODE standalone and then joint and set DIR to this directory. The control and intermediate files are retained for the three-stage comparison.","",
"```text","python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE DIR/complete-MODE.jsonl --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities DIR/complete.json --vh-validation calibrated-reconstruction --vh-reconstruction DIR/calibrated-reconstruction.json --vh-commands DIR/scripts13.json","python DIR/compare.py vh39 rerun complete","python DIR/report.py","```"]
(root/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")
