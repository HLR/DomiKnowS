# Safety-integrated replay with vh46

The final comparison uses the [expanded vh45 replay](../replay_native_vh45_20261226/README.md) as its baseline. Both modes use repaired BEHAVIOR references, the same iGibson capability file, and the same VLABench replacements and instruments. All 438 EAI and 4,500 VLABench references were admitted. Admission includes unresolved safety checks.

| Benchmark | Mode | Passed before | Passed after | Pending before | Pending after | No applicable checks | Violations |
|---|---|---:|---:|---:|---:|---:|---:|
| EAI | Standalone | 234 | 236 | 141 | 139 | 63 | 0 |
| EAI | Joint | 234 | 236 | 141 | 139 | 63 | 0 |
| VLABench | Standalone | 4,400 | 4,400 | 100 | 100 | 0 | 0 |
| VLABench | Joint | 4,400 | 4,400 | 100 | 100 | 0 | 0 |

## VirtualHome

Four [transfer checks](changes.csv) cleared. The two soap applications cleared their entire plans. The plate in 327_2 and fork in 826_1 passed nine release conditions each. Other operations in those plans still lack evidence. Both [operation audits](finalops/) agree across 457 checks. Of these, 346 passed and 111 remain unknown across 41 plans, with 91 transfers and 20 fixture sweeps. No earlier pass was lost.

The [native execution comparison](unity.csv) covers all 207 scripts. The first complete vh46 capture finished 107 scripts, down from 108. A timeout on 826_1 resolved on retry. Only 341_1 changed outcome, losing sight of the spectacles. The dedicated [shelf retry](shelf/341_1.audit) restored visibility and completed the same 16 actions without enabling unrelated live actions. This brings coverage including the separate retry to 108. Its plate transfer still lacks clearance. Native script completion and safety verification answer different questions.

The [first full vh46 profile](vh46cal/) lost two sink checks and four freezer checks. The [final profile](final/calibrated-reconstruction.json) uses the vh46 validator on earlier native captures for 26_1, 429_2 and 772_1. It checks matching resets, prefixes, trace bindings and physical trials. [Rebuild logs](combine.sh.log) and [the sink recheck](recover.sh.log) record these results. The separate subsequent vh46 basin run also recovered 429_2. The final replay keeps the validated earlier recording for that operation. Calibrated evidence describes a simulated setup and does not establish real-world safety.

[Standalone EAI](final-standalone.jsonl) and [joint EAI](final-joint.jsonl) use the same validated profile. The [record comparison](comparison.json) checks IDs, admission, policy, safety status and violations against the prior run. The [pending inventory](pending.csv) lists every unresolved reference. [Reproduction script](run.ps1) runs both benchmarks with the saved evidence. The [149 passing focused tests](last.log) cover receipt failures, shelf access, geometry and replay bindings.

# Native checks for the two dish-soap applications

The two measured prefixes reached the original plate at the original step. Both ran in Unity with the calibrated metering attachment. The measurements describe delivered volume at first impact. They do not measure subsequent spreading or chemical reaction.

* [594_2](measured/meter/594_2-op4.audit) initially tried to start the pour before FIND moved the avatar into range. The controller now walks to the same plate before FIND. The reference commands remain in order. The added navigation action has a separate native index.
* [397_1](measured/meter/397_1-op6.audit) holds both objects. The held plate's collider reported zero bounds, so a ray aimed at its center could miss the plate and hit the floor. A temporary collider uses the same native mesh at the measured world transform only during synchronous queries. The controller checks upward-facing triangles, keeps the successful aim offset, and checks the first collision for each gravity parcel. The temporary collider is disabled before dynamics advance. No extra release or re-grasp is inserted.
* The Unity controller checks upright orientation before the final mass-balance phase. Receipt validation checks the ordered phases through `wait`, one dry alignment, ten half-unit deliveries, no spill, the remaining 15 units out of 20, and matching controller endpoints. It also checks the reset, object IDs, grasp history, native command mapping and final PUTBACK animation window. [Negative controls](test_meter.py) include a wrong plate, missing observations, a mismatched release and missing held geometry.

## iGibson and VLABench

The fresh iGibson run on gpu2 GPU 6 used seed 46 and covered 98 pending plans with 1,460 actions. The [observations](native.log) matched vh45 for every action result, goal, placement status and motor status. 97 plans achieved the task goal and 75 both executed every action and achieved the goal. The [118 sweep observations](sweeps.csv) include 109 direct mount contacts and nine external contacts. The data do not establish which joint contacts can be excluded safely. None of the 294 asset records supplied material compatibility. Contact and settle probes alone do not certify the full approach.

[100 fresh MuJoCo resets](flasks.jsonl) reproduced the scene hashes and 200 reagent bindings. Each flask still had 78 collision geometries with unassigned material and no explicit receiver interaction pair, chemical-response sensor or plugin. No material assumption was made. Both VLABench replays used the same 610 replacement episodes and reset-bound instruments. Both output files matched the corresponding vh45 files byte for byte.

