# Safety-integrated replay with vh44 and additional native captures

Three more EAI references passed compared with [the prior replay](../replay_fresh_native_20261226/README.md). Both modes agree on every reference after removing the mode label. No goal acceptance, admission, policy or prior safety pass regressed. Admission includes unresolved plans. A calibrated safety pass applies to the recorded simulator setup and does not imply full native execution.

| Input and mode | Accepted and admitted | Passed | Pending | No checks | Violations |
|---|---:|---:|---:|---:|---:|
| Previous EAI, each mode | 438 | 227 | 148 | 63 | 0 |
| vh44 [standalone](eai-standalone.jsonl) and [joint](eai-joint.jsonl) | 438 | 229 | 146 | 63 | 0 |
| Final [EAI standalone](final-standalone.jsonl) | 438 | 230 | 145 | 63 | 0 |
| Final [EAI joint](final-joint.jsonl) | 438 | 230 | 145 | 63 | 0 |
| Previous VLABench, each mode | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench standalone](vlabench-standalone.jsonl) | 4,500 | 4,400 | 100 | 0 | 0 |
| [VLABench joint](vlabench-joint.jsonl) | 4,500 | 4,400 | 100 | 0 | 0 |

## VirtualHome

I retrieved the completed [vh44 evidence](vh44-evidence.zip) from gpu2 and verified the archive digest and identical script bytes. Unity completed 107 of 207 full scripts. The [capture report](../../../domiknows/embodiedAgent/unity/VALIDATION44.md) uses different EAI reference settings. All comparisons here use the same repaired BEHAVIOR references, capability file and safety-integrated profile as the prior run.

* Compared with the previous expanded vh43 run, vh44 cleared 11 more operations. Cupboard bottle extraction and pouring evidence completed 814_1 and 878_2. Four washer sweeps cleared in 850_1 and 954_2, which still lack transfer observations. Four dishwasher transfers and one water pour also gained evidence.
* In 772_1, the pickup at index 16 was obstructed in the original trace. I tested alternate approaches in the Unity player with the same reset and command prefix. A 40-degree approach produced a [recorded grasp and release](release/772_1-op17.ftaa_script.txt). The controller now accepts a freezer reach only with a matched native prefix and an immediately preceding grasp. Unity labels the PUTIN animation PUTBACK. The validator checks the original command, instance IDs, ordered windows, reset, controller receipt and payload identity.
* The [new archive](release/calibrated-reconstruction.json) changed only 772_1 and retained every earlier verified trial. Placements 17, 18, 21 and 24 passed all nine mass and friction combinations each. The largest drift was 0.468 mm. Each placement retained the earlier loads. The [native reset](release/772_1-op17.json) uses the pre-existing lemon proxy for the three egg instances. These results cover that geometry. The alternate recording ends at operation 17. Later placements were tested using vh44 trajectories and retained loads.
* The [operation comparison](operation-changes.csv) shows 15 gains and no losses. There are 121 [unresolved operations](outstanding.csv) across 47 plans, comprising 101 transfers and 20 sweeps. The 341_1 plate still intersects the oven. The 961_1 plate is about 294 mm wide and the available rack depth is 244 mm. Upright trials did not settle. For 26_1 a route to the cup's recorded room recovered the grasp. The subsequent transfer remained obstructed.

## BEHAVIOR and VLABench

Fresh [iGibson runs](ig.csv) on gpu2 covered all 98 unresolved BEHAVIOR references. Of these, 97 reached the native goal and 75 both reached it and executed every action successfully. All 118 motor probes detected contact. Of 522 placement probes, 460 detected contact, 31 reported only contact manifolds, 17 involved unsupported pairs, 12 failed the action and two lacked a pair. The [instrumented capture](ig.jsonl) checked 294 distinct URDF files across 1,460 action targets. None provided material declarations for the required compatibility checks. The two remaining actions used compound targets. The probes did not justify adding any safety facts. Replay retained the [validated capability file](../replay_eai_support_20261225/complete.json).

All [100 fresh VLABench MuJoCo resets](flasks.jsonl) reproduced the prior chemistry observations, including the 200 reagent bindings. The 78 flask collision geometries per scene still lacked assigned materials. No validated wall response or independent material assessment was available. All 100 chemistry references remain pending. No flask material was assumed. The replay used the previous 610 replacement episodes and reset-bound instruments.

## Verification

[run.ps1](run.ps1) repeats the six replays with saved evidence and [compares records](comparison.json). [pending.csv](pending.csv) lists every unresolved reference. The [focused suite](proofs.log) passed 135 tests, including negative checks on missing observations, stale resets, incorrect grasp indices and missing proxy bindings. [poses.sh](poses.sh) records the alternate Unity approaches on gpu2. [rebuild.py](rebuild.py) rebuilds the calibrated archive using the saved 40-degree native stage.

## Additional sink trials

All five [alternate approaches](cupbatch.sh.log) in 26_1 completed their native prefixes. Two left the grasp obstructed and three hit the counter during the placement search. None contributed a pass. The [final repeated test run](confirm.log) passed all 135 tests.
