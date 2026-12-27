# Safety-integrated replay with additional native evidence

The [baseline](../replay_safety_catalogue_20261225/README.md) and current runs use the same repaired EAI references, command sequence, iGibson capability file, VLABench replacements and instrumented chemistry inputs. Admission permits unresolved checks. These are replay decisions using archived and calibrated evidence, not end-to-end live robot successes.

| Replay | Goals accepted | Admitted | Passed | Pending | Violations | No checks |
|---|---:|---:|---:|---:|---:|---:|
| Previous EAI | 438 | 438 | 221 | 154 | 0 | 63 |
| [EAI standalone](expanded-standalone.jsonl) | 438 | 438 | 224 | 151 | 0 | 63 |
| [EAI joint](expanded-joint.jsonl) | 438 | 438 | 224 | 151 | 0 | 63 |
| Previous VLABench | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench standalone](vlabench-standalone.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench joint](vlabench-joint.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 |

## VirtualHome

The [five-plan controller archive](five.json) came from the existing gpu2 vh42/investigate70/test5 study. It changed reconstructed placement or observation timing and retained the graph, inventory and task identities. I checked the archive against the prior 207 scenes and ran both full EAI modes with it. These controller results apply to the calibrated layout. They do not prove stock scene reachability. The separate vh43 campaign was still running and is excluded.

* 286_2 gained a freezer sweep and a pour into a glass. 688_1 gained a cupboard close and two sink placements. Both used accessible shelf positions. Their native scripts did not establish complete task execution.
* 532_1 gained a cabinet close with a longer observation window.
* 417_2 and 911_1 gained dishwasher opening and closing evidence after the bottle was placed on the lower tray. Both still lack evidence for the soap transfer.
* I expanded the [slot search](slots.sh) for three plans using the original vh42 Unity recordings in an isolated PyBullet controller run. The [21 trials](slot-trials.jsonl) added one freezer placement at index 13 in 772_1. It passed all nine mass and friction combinations. The index 17 grasp remained obstructed. The search did not improve 487_1 or 837_2.

The [final archive](expanded.json) includes all [11 recovered operations](operation-gains.csv) with no previous trial removed. Both EAI modes were rerun with this archive. There are 141 [unresolved operations](remaining.csv) across 53 VirtualHome plans. The 317_2 alternate transfer from a different installation lacked the previously verified cabinet sweep and was excluded.

## BEHAVIOR

I reran the six sweep-only plans on gpu2 and tested 33 individual joint motions at each of three settling intervals. All 99 trials showed initial contact, even after 240 physics ticks. The smallest overlap at that time was 3.77 mm. Two doors changed open state during settling and a package moved 83 cm. These changes cannot certify the original operation. See the [native measurements](joints.jsonl). The previous [92-scene asset audit](../replay_eai_clearance_20261225/README.md) did not establish pair fit or material compatibility. All 98 pending BEHAVIOR references remain unresolved.

## VLABench

I rebuilt the 100 pending native MuJoCo scenes and matched every reset hash and both feed identities per episode. The [compiled model inventory](flasks.jsonl) showed 81 flask geometries per scene. Three had visual material names and 78 had no assigned material. No model supplied a sensor, plugin, custom numeric or text field, or flask body or geometry user data establishing chemical compatibility. All 200 pour assessments remain unresolved. No substitute flask grade was assumed.

## Verification

[run.ps1](run.ps1) repeats the final replays with saved evidence and [compares records](comparison.json). Standalone and joint results match on every reference after removing the mode label. All 207 VirtualHome records have a new archive digest. Five changed beyond that digest. No previous safety pass was lost. The comparison separates that from decision changes. The [measurement tests](test_receipts.py) reject a missing required observation for each of the 11 gains. Local tests passed 109 cases. The two PyBullet tests skipped locally passed on gpu2. No safety thresholds were changed.
