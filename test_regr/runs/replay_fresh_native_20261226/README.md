# Fresh simulator checks and safety-integrated replay

The [previous run](../replay_native_vh43_20261225/README.md) had 149 pending EAI and 100 pending VLABench references. One EAI plan, 837_2, now passes. All previously accepted goals, admissions and safety passes were retained. Standalone and joint outcomes match for every reference. Admission includes unresolved plans and does not establish physical safety.

| Replay | Goals accepted | Admitted | Passed | Pending | No checks | Violations |
|---|---:|---:|---:|---:|---:|---:|
| Previous EAI, each mode | 438 | 438 | 226 | 149 | 63 | 0 |
| [EAI standalone](eai-standalone.jsonl) | 438 | 438 | 227 | 148 | 63 | 0 |
| [EAI joint](eai-joint.jsonl) | 438 | 438 | 227 | 148 | 63 | 0 |
| Previous VLABench, each mode | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench standalone](vlabench-standalone.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench joint](vlabench-joint.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |

## VirtualHome

The earlier freezer search could find free space but failed to move the vegetable through the opening. The [updated controller](../../../domiknows/embodiedAgent/unity/freezer_routes.py) accounts for the offset between the object origin and collision box. It enters above the stored articles, crosses inside the compartment and lowers the payload vertically. Every candidate still goes through collision, reservation and release validation.

On the existing vh43 Unity recording of 837_2, the calibrated PyBullet controller cleared the vegetable at index 16 in 3,185 samples and the egg at index 19 in 3,260 samples. Both retained earlier loads and settled in all nine mass and friction combinations. The [seven-plan repeat](freezers.log) reproduced the [replay archive](calibrated-reconstruction.json) byte for byte. All prior trials remain intact. Four of the 24 operations in this repeat lack evidence, all in 772_1, starting with an obstructed egg grasp. This is a calibrated replay of native traces, not a new end-to-end Unity execution.

The [dishwasher retry](../../../domiknows/embodiedAgent/unity/fixture_trials.py) now keeps the output path separate from the optional alternate grasp trace. Eight additional wrist and reach comparisons used completed vh44 prefixes matched to the vh43 resets. None established a qualifying alternate grasp. The full vh44 capture was still in progress and was excluded from the comparison.

## Fresh BEHAVIOR runs

The [98 fresh iGibson episodes](ig.csv) on gpu2 attempted 1,462 actions and executed 1,404. The native goal check passed in 97 episodes. Only 75 both met the goal and executed every action successfully. The [raw observations](ig.jsonl) include action prefix status, metadata keys, state names, and placement and motor probes.

* All 118 motor probes detected contact. Of these, 116 encountered it at tick zero and 109 identified another link on the same body. These probes are diagnostic and do not establish an executed violation.
* In a second run of the [six sweep-only plans](sweeps.csv), all 12 operations still had contact. A diagnostic that omitted the immediate mount reached three endpoints, encountered eight contacts and timed out once. Omitting the mount can hide cabinet geometry, so none of those results qualified.
* Of 522 placement probes, 460 detected contact, 31 had only contact-manifold observations, 17 involved unsupported pairs, 12 failed the action and two lacked a pair. All 92 plans requiring transfer checks also lack independent material compatibility evidence. Placement alone cannot supply it.

The fresh probes supplied no qualifying new iGibson safety facts. Replay retained the [validated capability catalog](../replay_eai_support_20261225/complete.json). The 148 pending EAI plans comprise 98 BEHAVIOR and 50 VirtualHome plans.

## VLABench

The [100 fresh MuJoCo resets](flasks.jsonl) matched every prior scene and both reagent identities per episode. All 78 collision geometries per flask had unassigned material IDs and all fluid coefficients were zero. Mass and inertia matched across the scenes. No sensor, plugin or recorded material assessment established compatibility for either feed. The same 610 replacement episodes and validated instrument file were used. All 100 chemistry plans remain pending. No receiver material was assumed.

## Reproduction

[run.ps1](run.ps1) audits the saved evidence, starts both replay modes for each benchmark and checks the [record comparison](comparison.json). [pending.csv](pending.csv) lists missing observations and metadata for each remaining reference. [verify.py](verify.py) reruns the seven freezer plans on gpu2 using the existing vh43 stage. [test_routes.py](test_routes.py) checks the original evidence and rejects missing release conditions.

The [local suite](validated.log) passed 132 tests. All [four locally skipped PyBullet tests](physics.log) passed on gpu2. The audit now skips compacted action windows without native result and marker files. The [dishwasher rerun](wrist-final.jsonl) wrote 55 records and [saved its archive](wrist4.log) after the output path fix. The replay uses the independently verified freezer archive. Neither diagnostic retry code nor incomplete windows contributed any additional safety passes.
