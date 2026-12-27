# Native evidence review and vh43 safety-integrated replay

The [previous replay](../replay_native_review_20261225/README.md) used the same repaired EAI references, iGibson capability file, Unity commands, 610 VLABench replacement episodes and chemistry instruments. The updated Unity evidence comes from the completed [vh43 capture](../../../domiknows/embodiedAgent/unity/VALIDATION43.md) and two additional placement searches. The published vh43 report used different reference settings, so its EAI-wide counts are not used as the baseline.

| Benchmark and mode | Goals accepted | Admitted | Passed | Pending | Violations | No checks |
|---|---:|---:|---:|---:|---:|---:|
| Previous EAI | 438 | 438 | 224 | 151 | 0 | 63 |
| [EAI standalone](final-standalone.jsonl) | 438 | 438 | 226 | 149 | 0 | 63 |
| [EAI joint](final-joint.jsonl) | 438 | 438 | 226 | 149 | 0 | 63 |
| Previous VLABench | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench standalone](vlabench-standalone.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench joint](vlabench-joint.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |

## VirtualHome

A native script completion, an admitted plan and a safety pass measure different things. The full Unity capture completed 107 of 207 scripts, five more than the vh42 full capture. Both EAI modes were run with the unmodified vh43 archive, the wider slot search and the final orientation search. All three profiles gave the same plan-level decisions. The calibrated controllers measure modeled clearance and support and do not establish end-to-end physical execution.

[Operation changes](operation-changes.csv) compare the previous expanded run, original vh43 and final results. True means the operation had qualifying evidence.

* The cup-to-sink transfer in 317_2 and two plate-to-table transfers in 446_2 cleared both references. The dishwasher closures in 783_1 and 826_1 cleared their remaining sweeps, with transfers still pending.
* Four washer sweeps lost clearance in 850_1 and 954_2. The more accurate garment colliders touched the door within the required 1 mm clearance. These references already had unresolved transfers. Neither became a new violation.
* The [slot search](slots.sh) restored the egg placement at index 13 of 772_1 that stock vh43 lost. A [further orientation search](rot.sh) cleared the cheese and milk placements at indices 10 and 13 of 837_2. The trials used private copies of the controller on gpu2 and the same vh43 native recordings. No clearance or retention threshold changed. The next egg grasp intersects a drawing in 772_1. The vegetable route remains obstructed in 837_2. The plate in 487_1 still conflicts with reserved grasp access.

The [final controller archive](rotated/calibrated-reconstruction.json) changed only calibrated trials for 772_1 and 837_2 relative to vh43. Of 457 audited operations, 138 remain [unresolved](outstanding.csv) across 51 VirtualHome plans, down from 141 across 53 plans. The other 98 pending EAI plans are BEHAVIOR cases. This run reused [prior native iGibson observations](../replay_native_review_20261225/joints.jsonl) and the [asset audit](../replay_eai_clearance_20261225/README.md). Their missing transfer, clearance, power, cutting and heating evidence remains unresolved.

## VLABench

I rebuilt the 100 pending chemistry scenes in native VLABench on gpu2. [The observations](flasks.jsonl) match the recorded scene hashes and the order of both reagents in every episode. All 78 collision geometries on each flask had material ID −1. The contact parameter digest was identical across all 100 models. The three visual materials do not specify a wetted surface. No chemical response sensor, plugin, custom user data or independent stock-wall assessment was available. All 200 pour assessments remain unresolved. No substitute receiver material was assigned.

## Verification

[Pending references](pending.csv) lists missing observations and metadata by reference after verifying identical results across both modes.

[run.ps1](run.ps1) repeats the eight benchmark replays and [comparison](comparison.json) from saved evidence. The comparison separates archive digest changes from decision changes. [Receipt tests](test_receipts.py) challenge the eight positive operation checks and four washer clearances. The local suite passed 129 tests. The one locally skipped PyBullet test [passed on gpu2](physics.log).
